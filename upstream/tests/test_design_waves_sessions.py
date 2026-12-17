# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sessions of a design that tries its files as their designers end (design_tests' ``waves``): the session
that finishes the files of one that ended without its answer, a session that starts only when a worker is
free, and a design that is stopped between two waves and called again (design_sessions).

A design with waves changes its tree while designers still write: each settling of a wave commits its
candidates there, tries them, and commits what it accepted. A session copies that tree when it starts. The
first sessions of a round start before anything of the round is settled where there are as many workers as
sessions; a finishing session, and a first session that waited for a worker, start later, and what keeps their
copy apart from a settling is leaf_test_design._Turns. The rule these tests hold: every session of a round is
asked, and starts from, what the round found, whenever it starts, exactly as without waves. Its copy is made
of the copy of the tree that a round keeps from its first settling on, unless that is its last (such a
session waits for no settling), or, where that copy cannot be made, of the tree at rest, and leaves out what
the waves of its own round have committed since; its key, in a job's design call, names the tree as the round
found it; only its time is that of the moment it starts.

Every order here is held by events and none by a duration. A stand-in designer waits for a file that is
written when a wave's trial has begun or has returned, and the wrappers this module puts around
leaf_test_design's own functions wait for each other the same way (Watch). Every such wait is bounded
(WAIT), so that a broken run ends: a wait that ran out is recorded (``late``) and asserted where the order
is what the test stands on. Nothing asserts how long anything took; where a test is about time (the limit a
session is told), the clock is the test's own and moves only when the test moves it (Clock).

A trial of this fixture takes a quarter of a minute where the files lie on a shared file system, whatever
it tries. The tests that compare how a design ended (with waves as without, taken again as uninterrupted)
run every trial; the ones that stand on no trial's verdict (a session's key, its limit, whose turn the tree
is) put a stand-in in its place that runs nothing (canned), between the design's own commits.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import itertools
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_regressions_freeze as frozen
from test_leaf_test_design import RUN_ONE
from test_leaf_test_validity import POLICY
from nanolize import compiled, design_sessions, effort_runner, execution, leaf_test_design
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import freeze, invoke
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

# Seconds: the longest anything here waits for what it is ordered behind. A bound, never a measure: one wait
# lasts as long as a whole trial (a designer that answers when the next wave's trial has begun), so the bound
# is many times what a trial takes on a machine that is busy.
WAIT = 300
FOLDER = "tests/nanolize_contracts/"  # where designed files lie, each leaf's in a directory of its own
ONE = {**POLICY, "runner_workers": 1}  # the policy of a design whose sessions run one after the other
# What every session of a job's design call reads through the job (execution._design_reads gives a job's).
CONTEXT = {"original": "0" * 40, "plan": "p", "policy": {"design": True}, "targets": {"missing": ["every leaf"]}}
# One stand-in for every designer. It writes down what it was asked and which designed files its workspace
# held when it started (``held``; ``folders``: the directories they lie in, with the one all of them lie in),
# then does what the table of the test says for its leaf (``script``):
# ``after`` names the event it waits for, ``ends`` has it write its files and end without its answer, else it
# answers with ``files``: each with its text, or with ``writes`` written in its workspace and listed without.
# A further session of a leaf in one round (it is given a prefix for its files' names) does what ``more`` says,
# and a session that is asked again (it is given feedback) what ``again`` says, each a table as the leaf's own.
# The table of a call holds, beside the leaves' (``parts``), how long a stand-in waits at most (``wait``).
# A session that is given drafts lists them; one that is asked again and has no ``again`` gives its refused
# files up.
DESIGNER = """import json, os, sys, time
result, runs, events, script = sys.argv[1:5]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
leaf, directory = payload["leaf"]["id"], payload["directory"]
table = json.load(open(script))
part = table["parts"][leaf]
part = part["more"] if payload.get("name_prefix") else part
part = part.get("again", {"files": {}}) if payload["feedback"] else part
held = sorted(os.path.join(folder, name) for folder, _, names in os.walk(%(folder)r) for name in names)
folders = sorted(os.path.normpath(folder) for folder, _, _ in os.walk(%(folder)r))
with open(os.path.join(runs, "%%s-%%d.json" %% (leaf, os.getpid())), "w") as stream:
    json.dump({"leaf": leaf, "payload": payload, "held": held, "folders": folders, "at": time.time_ns()}, stream)
def listed(paths):
    return {"tests": [{"path": path, "features": [], "knowledge_ids": []} for path in paths]}
if payload["drafts"]:
    answer = listed(payload["drafts"])
else:
    until = time.time() + table["wait"]
    while part.get("after") and not os.path.exists(os.path.join(events, part["after"])) and time.time() < until:
        time.sleep(0.05)
    if part.get("ends") or part.get("writes"):
        os.makedirs(directory, exist_ok=True)
        for name, text in part["files"].items():
            open(directory + name, "w").write(text)
    if part.get("ends"):
        sys.exit(3)
    answer = listed([directory + name for name in sorted(part["files"])]) if part.get("writes") else {
        "tests": [{"path": directory + name, "content": text, "features": [], "knowledge_ids": []}
                  for name, text in sorted(part["files"].items())]}
open(result, "w").write(json.dumps(answer))
""" % {"folder": FOLDER}


def good(leaf):
    """A file that is a valid test of ``leaf``: it fails with the leaf's function knocked out."""
    return "import %s\n\n\ndef test_good():\n    assert %s.name(2) == '%s 2'\n" % (leaf, leaf, leaf)


def weak(leaf):
    """A file its trial refuses: it passes with the leaf's function knocked out."""
    return "import %s\n\n\ndef test_weak():\n    assert %s is not None\n" % (leaf, leaf)


def both(leaf):
    return {"test_good.py": good(leaf), "test_weak.py": weak(leaf)}


def git(tree, *argv):
    """What Git says in ``tree``, without a lock of its own: a question, asked while others may work there."""
    return subprocess.run(["git", *argv], cwd=tree, check=True, capture_output=True, text=True,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).stdout.strip()


def designed(tree):
    """The designed files that lie in ``tree``, tracked or not, without ``FOLDER``."""
    return sorted(str(Path(folder, name).relative_to(Path(tree) / FOLDER))
                  for folder, _, names in os.walk(Path(tree) / FOLDER) for name in names)


def canned(tree, plan, tests, policy, output, label, *arguments, **options):
    """A trial that runs nothing, for the tests that stand on no trial's own verdict (a session's key, the time
    it is told): it writes a record where a trial writes its own (and, as a trial, never over one that is
    there), accepts a file whose name ends with good.py and refuses every other as a trial refuses one that
    passes with its leaf knocked out. The commits before and after it are the design's own, so the tree goes
    through what it goes through around a trial that ran."""
    with Path(output).open("x") as stream:
        stream.write("{}\n")
    passed = [test for test in tests if test["path"].endswith("good.py")]
    return passed, [leaf_test_design._rejection(label, test, ["no_behavioral_knockout_failure"])
                    for test in tests if not test["path"].endswith("good.py")], []


class Clock:
    """A clock of the test's own, for leaf_test_design alone: it stands at the second the test began in and
    moves only when the test moves it (``moved``, seconds), so that what a design computes from it is exact.
    What waits for a process still reads the machine's own clock (``monotonic``)."""

    def __init__(self):
        self.began, self.moved, self.monotonic = float(int(time.time())), 0.0, time.monotonic

    def time(self):
        return self.began + self.moved


class Watch:
    """What a design did, in the order it did it (``seen``: (what, which, more...)), said to whoever is ordered
    behind it: a wrapper in this process, and a stand-in designer, by a file ``<what>-<which>`` in ``events``
    (written for what a stand-in may wait for, FILES: noting anything else does nothing a thread waits in,
    so it does not change which of two threads comes first).
    ``holds`` ({(what, which): (what, which), or a list of such}): whoever notes the first waits there until
    the second was noted (each of them), WAIT seconds at most (``late`` lists the waits that ran out). ``then``
    ({(what, which): a call}): what is called where the first is noted, after its wait: it may move a clock, or
    raise what stops the design."""

    FILES = ("trial", "tried", "left")

    def __init__(self, events, holds=None, then=None):
        self.events, self.holds, self.then = Path(events), dict(holds or {}), dict(then or {})
        self.seen, self.late, self._marks, self._lock = [], [], {}, threading.Lock()

    def _mark(self, key):
        with self._lock:
            return self._marks.setdefault(key, threading.Event())

    def note(self, what, which, *more):
        self.seen.append((what, which, *more))
        if what in self.FILES:
            (self.events / (what + "-" + which)).write_text("")
        self._mark((what, which)).set()
        behind = self.holds.get((what, which), [])
        for other in [behind] if isinstance(behind, tuple) else behind:
            if not self._mark(other).wait(WAIT):
                self.late.append(((what, which), other))
        if (what, which) in self.then:
            self.then[what, which]()

    def order(self):
        return [(what, which) for what, which, *_ in self.seen]

    def at(self, what, which):
        """Where (what, which) was first noted in ``seen``."""
        return self.order().index((what, which))

    def told(self, what, which):
        """What was noted with the first (what, which)."""
        return self.seen[self.at(what, which)][2:]


class Project:
    """A repository with a module for each of ``leaves`` (one function each, ``name``), the plan that makes each
    a leaf, and the stand-in designer with its records. Its design may be called more than once, by one job or
    by several: the sessions of two calls that ask the same of the same tree then have the same key."""

    def __init__(self, base, leaves):
        self.base, self.leaves = Path(base), tuple(leaves)
        self.root, self.runs, self.events, self.script = (self.base / name for name in ("repo", "runs", "events", "script.json"))
        for directory in (self.root / "tests", self.runs, self.events):
            directory.mkdir(parents=True)
        for name, text in {"core.py": "def run(value):\n    return value\n", "tests/run_one.py": RUN_ONE,
                           **{leaf + ".py": "def name(value):\n    return %r + str(value)\n" % (leaf + " ")
                              for leaf in self.leaves}}.items():
            (self.root / name).write_text(text)
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.commit = git(self.root, "rev-parse", "HEAD")
        self.manifest = build_agent_knowledge(self.root, {
            "schema_version": 1, "name": "Fixture", "goal": "Design", "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]},
                *({"id": leaf, "label": leaf.title(), "parent": "app", "paths": [leaf + ".py"]} for leaf in self.leaves)],
            "checks": [{"name": "core-output", "capabilities": ["core"], "compare": "output",
                        "argv": [sys.executable, "-B", "-c", "from core import run; print(run(3))"]}]})["manifest"]
        (self.base / "designer.py").write_text(DESIGNER)
        self.runner = effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(self.base / "designer.py"), "{result_path}", str(self.runs), str(self.events),
            str(self.script)]})
        self.template = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"],
                         "env": {"PYTHONPATH": "."}}
        self.places = itertools.count(1)

    def sessions(self, but=()):
        """What the stand-in wrote down of every session a runner was started for, in the order they started;
        ``but``: the names of the records that are left out (those of the job's earlier calls)."""
        return sorted((json.loads(path.read_text()) for path in self.runs.iterdir() if path.name not in but),
                      key=lambda run: run["at"])

    def design(self, parts, waves=True, *, rounds=1, policy=POLICY, holds=None, then=None, stops=(), clock=None,
               start_by=None, deadline=None, job=False, quick=False, more=None, unkept=False):
        """One call of design_tests for the project's leaves, ``parts`` being what each leaf's designer does
        (DESIGNER); a design without waves waits for nothing (no trial begins before its last designer ended).
        Neither design runs its accepted files once more together at the end (``together`` False), so the two
        differ in the waves alone. ``holds``, ``then``: Watch's. ``stops``: the exceptions the call may leave
        by (``raised`` then holds it). ``clock``: what leaf_test_design reads the time from (Clock). ``quick``:
        no trial runs (canned). ``job``: the call is a job's design call (design_sessions; a name where the
        project has several jobs): it works where execution._design_place puts the job's next call, in a private
        tree made anew from the same commit (as execution makes it), and may take over what the job's earlier
        calls that did not end completed. ``more``: further keywords of design_tests (``migrate``, ``progress``).
        ``unkept``: no copy of the tree can be kept for the sessions of a round (the place of one is taken by a
        file, as where there is no room for it): a session that starts late copies the design's tree.

        Returns what the call showed: ``accepted``, ``rejected`` and ``failures`` as two designs are compared
        by, ``tracked`` (the designed files its tree holds as committed), ``trials`` ([(the record's name, the
        files tried)]), ``sessions`` (what the stand-in wrote down of each session a runner was started for),
        ``kept`` (whether a copy of the tree is still kept when the call is over) and ``watch`` (Watch: what it
        did, in order). What is noted there, each with what it is told with:
        ``run``/``ran`` (a session is asked for: its payload and limit; it returned: its status, whether it was
        taken over), ``key`` (a session takes its key, in a job's call: the key, and the tree object of the commit
        the design's tree stands at then), ``copy`` (a session's workspace is copied from the design's tree: the
        tree's commit, what Git says is changed or added there, the designed files it holds), ``keep`` (the round keeps a copy of
        the tree: the same of the tree then), ``copied`` (a session's workspace is copied from that kept copy:
        the designed files it holds), ``start`` (a runner is started: the design's time, the limit),
        ``drafts`` (the files a session left are read), ``commit`` (numbered from 1: the commit, its files),
        ``trial``/``tried`` (by the record's name: the files, the repetitions), ``waited`` (the round's wait
        for a session returned, numbered from 1) and ``leaving``/``left`` (the design is said to be left, and
        has been: ``turn`` where a settling has the tree then, else ``round``)."""
        def unordered(part):
            return {key: unordered(value) if key in ("more", "again") else value for key, value in part.items() if key != "after"}
        self.script.write_text(json.dumps({"wait": WAIT, "parts": parts if waves else {
            leaf: unordered(part) for leaf, part in parts.items()}}))
        if job:
            home = self.base / (job if isinstance(job, str) else "job")
            place, identity = execution._design_place(home, "a" * 32)
            call = design_sessions.opened(place, CONTEXT, execution._design_before(home, place),
                                          {"test_designer": self.runner["run_timeout"]})
            place.mkdir(mode=0o700, parents=True)
        else:
            place, identity, call = self.base / ("design-%d" % next(self.places)), "b" * 32, None
            place.mkdir(mode=0o700)
        if unkept:
            (place / "kept").write_text("")
        tree = leaf_test_design._private_repository(self.root, self.commit, place / "tree")
        watch, before = Watch(self.events, holds, then), {path.name for path in self.runs.iterdir()}
        real = SimpleNamespace(trial=leaf_test_design._trial, run=leaf_test_design._run, commit=leaf_test_design._commit,
                               drafts=leaf_test_design._drafts, wait=leaf_test_design.wait, copytree=shutil.copytree,
                               agent=effort_runner.run_agent, take=design_sessions.Call.take,
                               leave=leaf_test_design._Turns.leave)
        commits, waits = itertools.count(1), itertools.count(1)
        now = time.time if clock is None else clock.time

        def within(path):
            return str(Path(path).relative_to(place))

        def trial(tree, plan, tests, policy, output, label, *arguments, **options):
            name = Path(output).name
            watch.note("trial", name, sorted(test["path"][len(FOLDER):] for test in tests), policy["repetitions"])
            try:
                return (canned if quick else real.trial)(tree, plan, tests, policy, output, label, *arguments, **options)
            finally:
                watch.note("tried", name)

        def run(role, tree, prompt, payload, schema, directory, config, *arguments, **options):
            watch.note("run", within(directory), payload, config["run_timeout"])
            receipt = real.run(role, tree, prompt, payload, schema, directory, config, *arguments, **options)
            watch.note("ran", within(directory), receipt["status"], "taken_over" in receipt)
            return receipt

        def commit(tree, parent, tests):
            head = real.commit(tree, parent, tests)
            watch.note("commit", str(next(commits)), head, sorted(test["path"][len(FOLDER):] for test in tests))
            return head

        def drafts(workspace, leaf, *arguments, **options):
            found = real.drafts(workspace, leaf, *arguments, **options)
            watch.note("drafts", leaf, sorted(path[len(FOLDER):] for path in found))
            return found

        def waited(*arguments, **options):
            found = real.wait(*arguments, **options)
            watch.note("waited", str(next(waits)))
            return found

        def copytree(source, target, *arguments, **options):
            # A copy of the design's tree: a session's, or the one the round keeps for the sessions that start
            # later (<the design's directory>/kept/tree), of which a session's copy is made then.
            session, kept = Path(target).name == "workspace", place / "kept" / "tree"
            if Path(source) == tree and (session or Path(target) == kept):
                # (Not the records a trial keeps in the tree under .nanolize: no copy takes them.)
                status = [line for line in git(tree, "status", "--porcelain", "--untracked-files=all").splitlines()
                          if not line.startswith("?? .nanolize/")]
                watch.note(*(("copy", within(Path(target).parent)) if session else ("keep", "tree")),
                           git(tree, "rev-parse", "HEAD"), status, designed(tree))
            elif Path(source) == kept and session:
                watch.note("copied", within(Path(target).parent), designed(kept))
            return real.copytree(source, target, *arguments, **options)

        def agent(role, workspace, prompt, schema, run_dir, **options):
            watch.note("start", within(Path(run_dir).parent), now(), options["config"]["run_timeout"])
            return real.agent(role, workspace, prompt, schema, run_dir, **options)

        def take(call, key, directory, *arguments, **options):
            # (Where the design's tree stands then, asked without a lock: a wave may be settled there meanwhile.)
            watch.note("key", within(directory), key, git(tree, "rev-parse", "HEAD^{tree}"))
            return real.take(call, key, directory, *arguments, **options)

        def leave(turns):
            where = "turn" if turns._changes else "round"  # (private: whether a settling has the tree)
            watch.note("leaving", where)
            real.leave(turns)
            watch.note("left", where)

        found = SimpleNamespace(project=self, place=place, tree=tree, watch=watch, call=call, raised=None, accepted=None)
        with contextlib.ExitStack() as stack:
            for where, name, wrapper in ((leaf_test_design, "_trial", trial), (leaf_test_design, "_run", run),
                                         (leaf_test_design, "_commit", commit), (leaf_test_design, "_drafts", drafts),
                                         (leaf_test_design, "wait", waited), (shutil, "copytree", copytree),
                                         (effort_runner, "run_agent", agent), (design_sessions.Call, "take", take),
                                         (leaf_test_design._Turns, "leave", leave)):
                stack.enter_context(patch.object(where, name, wrapper))
            if clock is not None:
                stack.enter_context(patch.object(leaf_test_design, "time", clock))
            try:
                accepted, rejected, failures, _ = leaf_test_design.design_tests(
                    tree, self.commit, plan_capabilities(tree, self.manifest, excluded=[]), list(self.leaves),
                    validate_policy(policy), leaf_test_design._template(self.template), place, identity, self.runner,
                    None, rounds, now() + 3000 if deadline is None else deadline, start_by, waves=waves, together=False,
                    **(more or {}))
                # What a comparison of two designs reads: the accepted paths, the rejections (path, round, reasons),
                # the failures, and below the files the tree holds as committed.
                found.accepted = sorted(test["path"][len(FOLDER):] for test in accepted)
                found.rejected = sorted((item["path"][len(FOLDER):], item["round"], item["reasons"]) for item in rejected)
                found.failures = failures
                if call is not None:
                    design_sessions.ended(place)  # as a job ends a call that returned, once its record is written
            except stops as error:
                found.raised = error
            finally:
                if call is not None:
                    design_sessions.left(place)  # as a job leaves a call, however it ended
        found.tracked = git(tree, "ls-files", FOLDER).split()
        found.kept = (place / "kept" / "tree").exists()  # whether a copy of the tree is still kept for sessions
        found.sessions = self.sessions(before)  # the sessions this call started a runner for
        found.trials = [(which, more[0]) for what, which, *more in watch.seen if what == "trial"]
        return found


def record(place):
    """What a design call's directory holds: {path: the digest of its bytes, or where a link points}, without
    the directories of the calls that followed it (call-<n>)."""
    found = {}
    for folder, names, files in os.walk(place):
        if Path(folder) == Path(place):
            names[:] = [name for name in names if not name.startswith("call-")]
        for name in files:
            path = Path(folder, name)
            found[str(path.relative_to(place))] = ("-> " + os.readlink(path) if path.is_symlink()
                                                   else hashlib.sha256(path.read_bytes()).hexdigest())
    return found


def interrupt():
    raise KeyboardInterrupt()


def writing(*leaves):
    """The hold by which a round settles nothing before the first sessions of ``leaves`` have started their
    runners (the round's first wait for a session has returned: one of the other leaves has ended). Their
    designers then still write when the first wave is settled, whichever thread the machine ran first."""
    return {("waited", "1"): [("start", "round-1/" + leaf) for leaf in leaves]}


class Waited(threading.Condition):
    """A condition that says when a thread begins to wait on it (``told``, called with the thread's name) and
    which threads wait (``waiting``): whether a thread waits for its turn is then something a test sees, and
    nothing it gives time to."""

    def __init__(self, told):
        super().__init__()
        self.told, self.waiting = told, []

    def wait(self, timeout=None):
        name = threading.current_thread().name
        self.waiting.append(name)
        self.told(name)
        try:
            return super().wait(timeout)
        finally:
            self.waiting.remove(name)


class TurnsTests(unittest.TestCase):
    """Whose turn the design's tree is (leaf_test_design._Turns), with threads and nothing else: sessions copy
    the tree, any number at once, and what settles a wave changes it, alone. A thread here says when it is in
    its turn, the condition the turns are taken under says when a thread waits for one (Waited), and a test
    goes on when a thread has come to the one or the other."""

    SOON = 30  # seconds a test waits for a thread of its own process: a bound, as WAIT

    def setUp(self):
        self.turns, self.seen, self.sources, self.reached = leaf_test_design._Turns(), [], {}, {}
        self.turns._held = Waited(lambda name: self.at(name).set())
        self.held = []  # what keeps a thread in its turn: let go when the test ends, however it ends
        self.addCleanup(lambda: [hold.set() for hold in self.held])

    def at(self, name):
        """What says that the thread ``name`` is in its turn, or waits for it."""
        return self.reached.setdefault(name, threading.Event())

    def waits(self, name):
        with self.turns._held:
            return name in self.turns._held.waiting

    def start(self, name, work):
        thread = threading.Thread(target=work, name=name, daemon=True)
        self.at(name)
        thread.start()
        return thread

    def copier(self, name, stays=False):
        """A thread that copies the tree; with ``stays`` it is in its turn until the test lets it go."""
        hold = threading.Event()
        self.held.append(hold)

        def work():
            with self.turns.copying() as source:
                self.sources[name] = source
                self.seen.append(name + " in")
                self.at(name).set()
                if stays:
                    hold.wait(self.SOON)
                self.seen.append(name + " out")
        return self.start(name, work), hold

    def changer(self, name):
        def work():
            with self.turns.changing():
                self.seen.append(name + " in")
                self.at(name).set()
                self.seen.append(name + " out")
        return self.start(name, work)

    def test_a_copy_waits_while_the_tree_is_changed(self):
        with self.turns.changing():
            copy, _ = self.copier("copy")
            self.assertTrue(self.at("copy").wait(self.SOON))
            self.assertEqual((self.waits("copy"), self.seen), (True, []))  # it waits for its turn, and is not in it
            self.seen.append("changed")
        copy.join(self.SOON)
        self.assertEqual((self.seen, self.sources), (["changed", "copy in", "copy out"], {"copy": None}))

    def test_a_change_waits_for_the_copies_that_are_being_made(self):
        one, first = self.copier("one", stays=True)
        other, second = self.copier("other", stays=True)  # any number at once
        self.assertTrue(self.at("one").wait(self.SOON) and self.at("other").wait(self.SOON))
        self.assertEqual(sorted(self.seen), ["one in", "other in"])
        change = self.changer("change")
        self.assertTrue(self.at("change").wait(self.SOON))
        self.assertEqual((self.waits("change"), sorted(self.seen)), (True, ["one in", "other in"]))
        first.set()
        one.join(self.SOON)
        self.assertEqual((self.waits("change"), sorted(self.seen)), (True, ["one in", "one out", "other in"]))
        second.set()
        other.join(self.SOON)
        change.join(self.SOON)
        self.assertEqual(self.seen[-3:], ["other out", "change in", "change out"])

    def test_a_change_waits_for_the_copiers_that_waited_for_the_change_before_it(self):
        # A round settles its next wave as soon as one has ended, in the same thread: the session that waited
        # for the tree meanwhile has its copy first. (Before, the next change began before that thread had run,
        # and a session waited as long as waves were due.)
        with self.turns.changing():
            self.seen.append("change 1")
            copy, _ = self.copier("copy")
            self.assertTrue(self.at("copy").wait(self.SOON))
            self.assertTrue(self.waits("copy"))
        with self.turns.changing():
            self.seen.append("change 2")
        copy.join(self.SOON)
        self.assertEqual(self.seen, ["change 1", "copy in", "copy out", "change 2"])

    def test_a_kept_copy_of_the_tree_is_given_at_once_and_takes_no_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            tree, place = Path(directory) / "tree", Path(directory) / "design" / "kept" / "tree"
            for name in ("core.py", ".git/config", ".nanolize/baselines/record.json", compiled.RUNTIME + "/build/x"):
                (tree / name).parent.mkdir(parents=True, exist_ok=True)
                (tree / name).write_text("VALUE = 1\n")
            with self.turns.copying() as source:  # nothing is kept: a copy is made of the tree, in a turn
                self.assertIsNone(source)
            self.turns.keep(tree, place)
            # What is kept is what a session's copy holds of the tree: not its repository, nor a trial's records,
            # nor what the compiled toolkit built there (a build directory holds the paths of the tree it is of).
            self.assertEqual(sorted(str(path.relative_to(place)) for path in place.rglob("*")), ["core.py"])
            with self.turns.changing():
                copy, hold = self.copier("copy", stays=True)
                self.assertTrue(self.at("copy").wait(self.SOON))
                # It is in while the tree is changed, with the kept copy to copy.
                self.assertEqual((self.waits("copy"), self.seen, self.sources), (False, ["copy in"], {"copy": place}))
            # And a change does not wait for it: the next one begins and ends while it still copies.
            change = self.changer("change")
            change.join(self.SOON)
            self.assertEqual(self.seen, ["copy in", "change in", "change out"])
            hold.set()
            copy.join(self.SOON)
            # When the round is over the copy is removed, and a session copies the tree again.
            self.turns.drop()
            self.assertFalse(place.exists())
            with self.turns.copying() as source:
                self.assertIsNone(source)
            self.turns.drop()  # with nothing kept: nothing to remove
            # Where the copy cannot be made, none is kept: the sessions wait for the tree as without one.
            (Path(directory) / "taken").write_text("")
            self.turns.keep(tree, Path(directory) / "taken" / "kept" / "tree")
            self.assertIsNone(self.turns.source)
            with self.turns.copying() as source:
                self.assertIsNone(source)

    @unittest.skipIf(os.geteuid() == 0, "the administrator removes a file whatever its directory's mode")
    def test_a_kept_copy_is_removed_though_a_directory_of_it_is_closed_and_the_next_round_keeps_one(self):
        # A copy keeps the modes of the tree, and a tree may hold a directory that cannot be written (those of a Go
        # module cache are so). Before, such a copy stayed when the round was over, the next round found the
        # place taken and kept none, and its sessions waited for settlings again.
        with tempfile.TemporaryDirectory() as directory:
            tree, place = Path(directory) / "tree", Path(directory) / "design" / "kept" / "tree"
            (tree / "vendor" / "mod").mkdir(parents=True)
            (tree / "vendor" / "mod" / "lib.go").write_text("package lib\n")
            (tree / "vendor" / "mod").chmod(stat.S_IRUSR | stat.S_IXUSR)
            try:
                for round_of_the_design in (1, 2):
                    self.turns.keep(tree, place)
                    self.assertEqual((self.turns.source, sorted(str(path.relative_to(place)) for path in place.rglob("*"))),
                                     (place, ["vendor", "vendor/mod", "vendor/mod/lib.go"]), round_of_the_design)
                    self.assertFalse(os.access(place / "vendor" / "mod", os.W_OK))
                    self.turns.drop()
                    self.assertEqual((self.turns.source, place.exists()), (None, False), round_of_the_design)
            finally:
                (tree / "vendor" / "mod").chmod(stat.S_IRWXU)

    def test_what_lies_at_the_place_of_a_kept_copy_is_removed_before_one_is_made(self):
        # What an earlier copy left there (a design that was killed while it kept one): the copy is kept all the
        # same, and holds the tree alone.
        with tempfile.TemporaryDirectory() as directory:
            tree, place = Path(directory) / "tree", Path(directory) / "design" / "kept" / "tree"
            for folder, name in ((tree, "core.py"), (place / "stale", "old.py")):
                folder.mkdir(parents=True)
                (folder / name).write_text("VALUE = 1\n")
            self.turns.keep(tree, place)
            self.assertEqual((self.turns.source, sorted(str(path.relative_to(place)) for path in place.rglob("*"))),
                             (place, ["core.py"]))

    def test_a_link_at_the_place_of_a_kept_copy_is_removed_and_nothing_behind_it_is_touched(self):
        # Something wrote a link to a directory where the copy is kept: the link goes, the copy is kept, and the
        # directory behind the link keeps its files and its modes. (Taken for a directory, the link stayed, what
        # lay behind it was opened to the account, and no copy was kept in any round.) A file there goes too.
        with tempfile.TemporaryDirectory() as directory:
            tree, place, behind = Path(directory) / "tree", Path(directory) / "design" / "kept" / "tree", Path(directory) / "other"
            for folder in (tree, behind / "closed", place.parent):
                folder.mkdir(parents=True)
            (tree / "core.py").write_text("VALUE = 1\n")
            (behind / "closed" / "kept.txt").write_text("theirs\n")
            (behind / "closed").chmod(stat.S_IRUSR | stat.S_IXUSR)
            try:
                place.symlink_to(behind, target_is_directory=True)
                self.turns.keep(tree, place)
                self.assertEqual((self.turns.source, place.is_symlink(), sorted(path.name for path in place.iterdir())),
                                 (place, False, ["core.py"]))
                self.assertEqual((stat.S_IMODE((behind / "closed").stat().st_mode), (behind / "closed" / "kept.txt").read_text()),
                                 (stat.S_IRUSR | stat.S_IXUSR, "theirs\n"))
                self.turns.drop()
                place.write_text("a file\n")
                self.turns.keep(tree, place)
                self.assertEqual((self.turns.source, sorted(path.name for path in place.iterdir())), (place, ["core.py"]))
            finally:
                (behind / "closed").chmod(stat.S_IRWXU)

    def test_a_copy_that_is_not_made_whole_leaves_nothing_at_its_place(self):
        with tempfile.TemporaryDirectory() as directory:
            tree, place = Path(directory) / "tree", Path(directory) / "design" / "kept" / "tree"
            tree.mkdir()
            for name in ("a.py", "b.py"):
                (tree / name).write_text("VALUE = 1\n")
            copytree = shutil.copytree

            def ending(error):
                """shutil.copytree, ended by ``error`` when the first of the tree's two files is copied."""
                def one(file, where):
                    if Path(file).name == "b.py":
                        raise error
                    return shutil.copy2(file, where)
                return lambda source, target, **options: copytree(source, target, copy_function=one, **options)
            # A stop of the worker (its signal raises it wherever the round's thread is) is no error of the machine:
            # it passes, and what was copied till then is removed. (Before, it stayed: the round knew of no copy.)
            with patch.object(shutil, "copytree", ending(execution.JobCancelled("Worker interrupted"))), \
                    self.assertRaises(execution.JobCancelled):
                self.turns.keep(tree, place)
            self.assertEqual((self.turns.source, place.exists()), (None, False))
            # An error of the machine (no room) is swallowed as before: none is kept, and nothing stays either.
            with patch.object(shutil, "copytree", ending(OSError(errno.ENOSPC, "No space left on device"))):
                self.turns.keep(tree, place)
            self.assertEqual((self.turns.source, place.exists()), (None, False))
            self.turns.keep(tree, place)
            self.assertEqual((self.turns.source, sorted(path.name for path in place.iterdir())), (place, ["a.py", "b.py"]))

    def test_a_session_that_waits_for_the_tree_does_not_start_once_the_design_is_left(self):
        with tempfile.TemporaryDirectory() as directory:
            base, receipts = Path(directory), []
            (base / "tree").mkdir()
            (base / "tree" / "core.py").write_text("VALUE = 1\n")
            config = effort_runner.normalize_runner_config({"runner_argv": [sys.executable, "-B", "-c", "pass"]})

            def session():
                receipts.append(leaf_test_design._run("test_designer", base / "tree", "prompt", {"feedback": []},
                                                      leaf_test_design.DESIGN_SCHEMA, base / "session", config,
                                                      turns=self.turns))
                self.at("session").set()
            with self.turns.changing():  # the settling that does not end: an error leaves it
                waiting = self.start("session", session)
                self.assertTrue(self.at("session").wait(self.SOON))
                self.assertEqual((self.waits("session"), self.turns.left, receipts), (True, False, []))
                self.turns.leave()
            waiting.join(self.SOON)
            # It has its turn then, and takes none of it: no copy of the tree, no runner, and a receipt that says
            # what that of a session too late to start says. So one that asks only now.
            self.assertEqual((self.turns.left, receipts), (True, [{"status": "design_deadline"}]))
            self.start("session", session).join(self.SOON)
            self.assertEqual((receipts, (base / "session").exists()), ([{"status": "design_deadline"}] * 2, False))


class Designs(unittest.TestCase):
    """Staged designs, each in a directory of its own; one that several tests read is made once (``staged``)."""

    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.base, cls.kept, cls.names = Path(temporary.name), {}, itertools.count(1)
        cls.addClassCleanup(lambda: [design_sessions.left(place) for place in list(design_sessions._OPEN)])

    def project(self, *leaves):
        return Project(self.base / ("project-%d" % next(self.names)), leaves)

    def staged(self, name, make):
        if name not in self.kept:
            self.kept[name] = make()
        return self.kept[name]

    def same(self, one, other):
        """Two designs ended the same: the accepted paths, the rejections (path, round, reasons), the failures
        and the designed files their trees hold as committed."""
        self.assertEqual((one.accepted, one.rejected, one.failures, one.tracked),
                         (other.accepted, other.rejected, other.failures, other.tracked))

    @staticmethod
    def asked(run):
        """What a session was asked (its payload), without the limit it was told: that follows the clock."""
        return {name: value for name, value in run["payload"].items() if name != "session_seconds"}


class FinishingSessionTests(Designs):
    """A round with a session that finishes the files of one which ended without its answer."""

    PARTS = {"fast": {"files": both("fast")},
             # It ends without its answer, its two files written, once the trial of the first wave has begun.
             "stopped": {"after": "trial-baseline-1.json", "ends": True, "files": both("stopped")},
             "slow": {"after": "trial-baseline-1-w2.json", "files": {"test_good.py": good("slow")}}}
    FINISH = "round-1/stopped/finish"

    def designs(self, kept=True):
        def make():
            # The trial of the first wave (fast's files) goes on only when the finishing session of the leaf
            # stopped has started its runner: it was asked for while the wave was tried and waited for nothing
            # (the round keeps a copy of the tree for it). ``kept`` False: no copy can be kept, and the trial
            # goes on when that session has been asked for: it then finds the tree being changed, whatever the
            # machine, and waits for it. (Both as the design call of a job, two jobs of one project: each session
            # then has its key, and the same session of the two designs the same key where it reads the same.)
            project = self.project(*self.PARTS)
            waved = project.design(self.PARTS, rounds=2, job="waved", unkept=not kept, holds={
                **writing("stopped", "slow"), ("trial", "baseline-1.json"): ("start" if kept else "run", self.FINISH)})
            return waved, project.design(self.PARTS, waves=False, rounds=2, job="plain")
        return self.staged("finishing" if kept else "finishing-unkept", make)

    def test_a_finishing_session_starts_while_the_wave_that_is_being_tried_goes_on(self):
        # Three leaves, a worker for each: every session had its copy of the tree when the first wave fell due.
        # The round keeps a copy all the same (its first settling is not its last), and the session that is
        # asked for while that wave is tried, to finish the files of the leaf stopped, copies that one and
        # starts: the trial went on only when its runner had started. (Before, a copy was kept only for a
        # session that had not asked for its own, and this one waited for the settling.)
        waved, _ = self.designs()
        watch = waved.watch
        self.assertEqual(watch.late, [])
        self.assertLess(watch.at("keep", "tree"), watch.at("trial", "baseline-1.json"))
        self.assertLess(watch.at("trial", "baseline-1.json"), watch.at("run", self.FINISH))
        self.assertLess(watch.at("copied", self.FINISH), watch.at("start", self.FINISH))
        self.assertLess(watch.at("start", self.FINISH), watch.at("tried", "baseline-1.json"))
        # The copy was made of the tree as the round found it, at rest: no designed file, nothing changed.
        head, status, files = watch.told("keep", "tree")
        self.assertEqual((git(waved.tree, "rev-parse", head + "^{tree}"), status, files),
                         (git(waved.tree, "rev-parse", waved.project.commit + "^{tree}"), [], []))
        self.assertEqual(watch.told("copied", self.FINISH), ([],))
        # One copy for the round, though three waves were settled: the later ones find it there. (The round that
        # follows keeps its own where its two sessions end apart.)
        third = watch.at("trial", "baseline-1-w3.json")
        self.assertEqual([item[:2] for item in watch.seen[:third] if item[0] == "keep"], [("keep", "tree")])
        # The design's tree itself the session never copied, and the round's copy is gone with the round.
        self.assertEqual([item[:2] for item in watch.seen if item[0] == "copy" and item[1] == self.FINISH], [])
        self.assertFalse(waved.kept)

    def test_where_no_copy_can_be_kept_a_finishing_session_copies_the_tree_when_the_wave_being_tried_is_settled(self):
        waved, _ = self.designs(kept=False)
        watch = waved.watch
        self.assertEqual(watch.late, [])  # the order came about: the session was asked for while wave 1 was tried
        self.assertLess(watch.at("trial", "baseline-1.json"), watch.at("run", self.FINISH))
        self.assertLess(watch.at("run", self.FINISH), watch.at("tried", "baseline-1.json"))
        # The first wave: its candidates committed (1), tried, and what it accepted committed (2). The copy for
        # the finishing session was made after that, and before anything of the next wave.
        self.assertEqual([watch.told("commit", number)[1] for number in "12"],
                         [["fast/test_good.py", "fast/test_weak.py"], ["fast/test_good.py"]])
        self.assertLess(watch.at("commit", "2"), watch.at("copy", self.FINISH))
        self.assertLess(watch.at("copy", self.FINISH), watch.at("commit", "3"))
        # The tree was at rest while it was copied, at that commit, nothing in it changed or added: it held the
        # file of the leaf fast that the wave accepted, and not the candidate the wave refused.
        head, status, files = watch.told("copy", self.FINISH)
        self.assertEqual((head, status, files), (watch.told("commit", "2")[0], [], ["fast/test_good.py"]))

    def test_a_finishing_session_starts_from_the_tree_as_the_round_found_it_with_the_files_it_is_to_finish(self):
        # Its workspace holds no designed file of the round but its own: not the candidates of wave 1, which lay
        # in the tree while they were tried. It is what the finishing session of the design without waves
        # starts from, and it is asked the same. So it is where no copy of the tree can be kept and the session
        # copies the tree itself when wave 1 is settled: not the candidate wave 1 refused, and not the file
        # wave 1 accepted either, which the tree held when the copy was made.
        for kept in (True, False):
            waved, plain = self.designs(kept)
            self.assertEqual(waved.watch.late, [], kept)
            if kept:
                self.assertEqual(waved.watch.told("copied", self.FINISH), ([],))
            else:
                self.assertEqual(waved.watch.told("copy", self.FINISH)[2], ["fast/test_good.py"])
            finishing, plainly = (next(run for run in found.sessions if run["payload"]["drafts"]) for found in (waved, plain))
            self.assertEqual((finishing["held"], finishing["folders"]),
                             ([FOLDER + "stopped/test_good.py", FOLDER + "stopped/test_weak.py"], [FOLDER[:-1], FOLDER + "stopped"]),
                             kept)
            self.assertEqual((finishing["held"], finishing["folders"], self.asked(finishing)),
                             (plainly["held"], plainly["folders"], self.asked(plainly)), kept)
            self.assertEqual(finishing["payload"]["existing_paths"], [], kept)

    def test_the_key_of_a_finishing_session_names_the_tree_as_the_round_found_it(self):
        # In a job's design call a session's key holds the tree its workspace is a copy of (design_sessions). A
        # session of a round starts from the tree as the round found it, so that is the tree its key names. The
        # finishing session took its key while wave 1 was tried, the design's tree at the commit of the wave's
        # candidates: its key is the one the same session has in the design without waves (the same request of
        # the same project to the same runner), whose tree nothing changed before the session.
        waved, plain = self.designs()
        watch = waved.watch
        self.assertEqual(watch.late, [])
        key, content = watch.told("key", self.FINISH)
        accepted, candidates, base = (git(waved.tree, "rev-parse", commit + "^{tree}") for commit in (
            watch.told("commit", "2")[0], watch.told("commit", "1")[0], waved.project.commit))
        self.assertEqual(len({accepted, candidates, base}), 3)
        self.assertLess(watch.at("key", self.FINISH), watch.at("commit", "2"))
        self.assertLess(watch.at("key", self.FINISH), watch.at("copied", self.FINISH))
        self.assertEqual(content, candidates)  # where the design's tree was then, which the session does not read
        self.check_keys(waved, plain, key, base)
        # Where no copy of the tree can be kept, it took its key when wave 1 was settled, the design's tree at
        # rest at the commit of what the wave accepted: the same key.
        waved, plain = self.designs(kept=False)
        watch = waved.watch
        self.assertEqual(watch.late, [])
        other, content = watch.told("key", self.FINISH)
        accepted, candidates, base = (git(waved.tree, "rev-parse", commit + "^{tree}") for commit in (
            watch.told("commit", "2")[0], watch.told("commit", "1")[0], waved.project.commit))
        self.assertLess(watch.at("commit", "2"), watch.at("key", self.FINISH))
        self.assertLess(watch.at("key", self.FINISH), watch.at("copy", self.FINISH))
        self.assertEqual(content, accepted)  # where the tree was then: never at the candidates' commit
        self.check_keys(waved, plain, other, base)

    def check_keys(self, waved, plain, key, base):
        watch = waved.watch
        self.assertRegex(key or "no key", "^[0-9a-f]{64}$")
        self.assertEqual(json.loads((waved.place / self.FINISH / design_sessions.KEY).read_text())["sha256"], key)
        # The first sessions of the round, three workers for three leaves, took theirs before any wave: each
        # has the key it has without waves. So has the finishing session.
        for leaf in self.PARTS:
            self.assertEqual(watch.told("key", "round-1/" + leaf), plain.watch.told("key", "round-1/" + leaf), leaf)
            self.assertEqual(watch.told("key", "round-1/" + leaf)[1], base)
        self.assertEqual(plain.watch.told("key", self.FINISH)[1], base)
        self.assertEqual(key, plain.watch.told("key", self.FINISH)[0])

    def test_the_files_a_finishing_session_returns_are_settled_in_a_later_wave_and_end_as_without_waves(self):
        waved, plain = self.designs()
        # Three waves: the fast leaf's files, then the files the finishing session returned, then the slow leaf's.
        self.assertEqual(waved.trials, [("baseline-1.json", ["fast/test_good.py", "fast/test_weak.py"]),
                                        ("baseline-1-w2.json", ["stopped/test_good.py", "stopped/test_weak.py"]),
                                        ("baseline-1-w3.json", ["slow/test_good.py"])])
        self.assertEqual(plain.trials, [("baseline-1.json", ["fast/test_good.py", "fast/test_weak.py", "slow/test_good.py",
                                                             "stopped/test_good.py", "stopped/test_weak.py"])])
        self.assertEqual(sorted(path.name for path in waved.place.glob("baseline-*")),
                         ["baseline-1-w2.json", "baseline-1-w3.json", "baseline-1.json"])
        self.same(waved, plain)
        self.assertEqual((waved.accepted, [(path, number, reasons[0]) for path, number, reasons in waved.rejected]),
                         (["fast/test_good.py", "slow/test_good.py", "stopped/test_good.py"],
                          [("fast/test_weak.py", 1, "no_behavioral_knockout_failure"),
                           ("stopped/test_weak.py", 1, "no_behavioral_knockout_failure")]))
        # The failure of the session that ended without its answer says how many files it left, once.
        self.assertEqual(waved.failures, [{"round": 1, "capability": "stopped", "status": "failed", "drafts": 2}])
        # One finishing session, with the payload of the session it follows but for its files and its limit.
        first, finishing = (run["payload"] for run in waved.sessions
                            if run["leaf"] == "stopped" and not run["payload"]["feedback"])
        own = {"drafts", "session_seconds"}
        self.assertEqual((first["drafts"], finishing["drafts"]),
                         ([], [FOLDER + "stopped/test_good.py", FOLDER + "stopped/test_weak.py"]))
        self.assertEqual({key: value for key, value in finishing.items() if key not in own},
                         {key: value for key, value in first.items() if key not in own})

    def test_a_leaf_whose_file_a_wave_refused_is_asked_again_as_it_is_without_waves(self):
        # Each of the leaves fast and stopped has its valid test and a file its trial refused: the round that
        # follows asks each to correct that file (a rework), with the refusal as its feedback. So it is without
        # waves, and so it must be with them, whichever wave of the round tried the file.
        waved, plain = self.designs()
        again = [{run["leaf"]: [(item["path"][len(FOLDER):], item["reasons"]) for item in run["payload"]["feedback"]]
                  for run in found.sessions if run["payload"]["feedback"]} for found in (waved, plain)]
        self.assertEqual(sorted(again[1]), ["fast", "stopped"])
        self.assertEqual({leaf: [path for path, _ in told] for leaf, told in again[1].items()},
                         {"fast": ["fast/test_weak.py"], "stopped": ["stopped/test_weak.py"]})
        self.assertEqual(again[0], again[1])

    def test_a_session_that_waits_for_the_tree_copies_it_before_the_next_wave_is_settled(self):
        # While wave 1 is tried, the finishing session of the leaf stopped is asked for and waits for the tree,
        # and the leaf next ends: when wave 1 is settled, wave 2 is due at once. The session that waited comes
        # first. (Before, a due wave overtook it, and it waited as long as waves were due, each for the length
        # of a trial.)
        # (Where no copy of the tree can be kept: the one case in which a session waits for the tree.)
        parts = {"fast": {"files": {"test_good.py": good("fast")}},
                 "stopped": {"after": "trial-baseline-1.json", "ends": True, "files": {"test_good.py": good("stopped")}},
                 "next": {"after": "trial-baseline-1.json", "files": {"test_good.py": good("next")}}}
        found = self.project(*parts).design(parts, quick=True, unkept=True, holds={
            **writing("stopped", "next"), ("trial", "baseline-1.json"): ("run", self.FINISH),
            ("tried", "baseline-1.json"): ("ran", "round-1/next")})
        watch = found.watch
        self.assertEqual(watch.late, [])
        self.assertEqual(found.trials[0], ("baseline-1.json", ["fast/test_good.py"]))
        self.assertLess(watch.at("run", self.FINISH), watch.at("commit", "2"))
        self.assertLess(watch.at("ran", "round-1/next"), watch.at("commit", "2"))
        self.assertLess(watch.at("commit", "2"), watch.at("copy", self.FINISH))
        # Commit 3 is the next wave's commit of its candidates: the tree is changed again from there.
        self.assertLess(watch.at("copy", self.FINISH), watch.at("commit", "3"),
                        [item[:2] for item in watch.seen if item[0] in ("commit", "copy", "trial")])
        self.assertEqual(found.accepted, ["fast/test_good.py", "next/test_good.py", "stopped/test_good.py"])

    def test_the_files_a_session_left_are_read_while_a_wave_is_tried_and_are_its_own(self):
        # design() reads which files a session left (_drafts) outside the turn a copy takes: it asks the tree
        # whether it holds a file at a path of the leaf's own directory, while a settling may have the tree at
        # the commit of its candidates. No settling adds or removes a file there: a wave's candidates are of
        # leaves whose sessions have all ended, each in its own leaf's directory (the gate before a run), and a
        # checkout touches only the paths in which two commits differ. So the answer is the one a tree at rest
        # gives, and no test can show a draft taken for a file of the tree, or a file of the tree for a draft.
        waved, plain = self.designs()
        watch = waved.watch
        self.assertEqual(watch.late, [])
        self.assertLess(watch.at("commit", "1"), watch.at("drafts", "stopped"))  # the candidates of wave 1 lay in the tree
        self.assertLess(watch.at("drafts", "stopped"), watch.at("commit", "2"))
        for found in (waved, plain):
            self.assertEqual(found.watch.told("drafts", "stopped"), (["stopped/test_good.py", "stopped/test_weak.py"],))


class RetakeTests(Designs):
    """A job's design that is stopped between two waves and called again: the call that follows takes over the
    sessions that completed (design_sessions) and tries every file anew, in a directory and a tree of its own."""

    # (The slow leaf's designer leaves its files in its workspace and lists them without their text: the call
    # that follows reads them where it took the session over.)
    PARTS = {"fast": {"files": both("fast")},
             "slow": {"after": "trial-baseline-1.json", "writes": True, "files": both("slow")}}
    FILES = ["fast/test_good.py", "fast/test_weak.py", "slow/test_good.py", "slow/test_weak.py"]

    def designs(self):
        def make():
            project = self.project(*self.PARTS)
            # The first call: wave 1 (the fast leaf's files) is settled, wave 2 (the slow leaf's) is tried, and the
            # process is interrupted when that trial has returned, before anything of the wave is accepted.
            first = project.design(self.PARTS, job=True, stops=KeyboardInterrupt, holds=writing("slow"),
                                   then={("tried", "baseline-1-w2.json"): interrupt})
            before = record(first.place)
            # What the first call left of its trials and its tree cannot be opened while the next call works: a
            # call that read or wrote any of it would stop there.
            closed = [first.place / name for name in ("baseline-1.json", "baseline-1-w2.json", "tree", "tree.git")]
            modes = [path.stat().st_mode & 0o777 for path in closed]
            try:
                for path in closed:
                    path.chmod(0)
                second = project.design(self.PARTS, job=True)
            finally:
                for path, mode in zip(closed, modes):
                    path.chmod(mode)
            # The same job when nothing interrupts its design.
            whole = self.project(*self.PARTS).design(self.PARTS, job=True, holds=writing("slow"))
            return SimpleNamespace(project=project, first=first, second=second, whole=whole, before=before,
                                   after=record(first.place))
        return self.staged("retake", make)

    def test_a_design_stopped_between_two_waves_is_taken_again_without_a_runner_and_tries_each_file_once(self):
        found = self.designs()
        first, second, whole = found.first, found.second, found.whole
        # The first call: wave 1 was settled (its file accepted and committed), wave 2 was tried, then it stopped.
        self.assertIsInstance(first.raised, KeyboardInterrupt)
        self.assertEqual(first.trials, [("baseline-1.json", self.FILES[:2]), ("baseline-1-w2.json", self.FILES[2:])])
        self.assertEqual([first.watch.told("commit", number)[1] for number in "123"],
                         [self.FILES[:2], self.FILES[:1], self.FILES[2:]])
        self.assertEqual(sorted(path.name for path in first.place.glob("baseline-*")), ["baseline-1-w2.json", "baseline-1.json"])
        self.assertEqual(sorted(run["leaf"] for run in first.sessions), ["fast", "slow"])
        # The call that follows works inside the first one's directory, where a job puts it, in a tree made anew
        # from the same commit: the first call's tree is left where the interrupt found it, at the commit of
        # wave 2's candidates.
        self.assertEqual((second.place, second.tree), (first.place / "call-2", first.place / "call-2" / "tree"))
        self.assertEqual(git(first.tree, "rev-parse", "HEAD"), first.watch.told("commit", "3")[0])
        # (Its own commits: one for each of its waves, of what the wave accepted.)
        self.assertEqual(git(second.tree, "rev-list", "--count", found.project.commit + "..HEAD"), str(len(second.trials)))
        # No runner was started: both sessions that completed were taken over.
        self.assertEqual(second.sessions, [])
        self.assertEqual(sorted((which, status, taken) for what, which, status, taken in (
            item for item in second.watch.seen if item[0] == "ran")),
            [("round-1/fast", "completed", True), ("round-1/slow", "completed", True)])
        self.assertEqual(second.call.counts(), {"taken_over": 2, "ran": 0})
        # (The workspace of a session that was taken over holds the files it left in its leaf's directory alone.)
        self.assertEqual(sorted(str(path.relative_to(second.place)) for path in second.place.glob("round-1/*/workspace/**/*")
                                if path.is_file()), ["round-1/slow/workspace/" + FOLDER + name for name in self.FILES[2:]])
        # Every file was tried again, each once, in one trial or two (both sessions ended at once, so the waves
        # fall as the threads do), under the names a first wave and a second have.
        tried = [name for _, files in second.trials for name in files]
        self.assertEqual(sorted(tried), self.FILES)
        self.assertIn([name for name, _ in second.trials], (["baseline-1.json"], ["baseline-1.json", "baseline-1-w2.json"]))
        self.assertEqual(sorted(path.name for path in second.place.glob("baseline-*")), sorted(name for name, _ in second.trials))
        # And the design ended as one that nothing interrupted.
        self.assertIsNone(second.raised)
        self.same(second, whole)
        self.assertEqual((whole.accepted, [(path, number, reasons[0]) for path, number, reasons in whole.rejected],
                          whole.failures, sorted(run["leaf"] for run in whole.sessions)),
                         (["fast/test_good.py", "slow/test_good.py"],
                          [("fast/test_weak.py", 1, "no_behavioral_knockout_failure"),
                           ("slow/test_weak.py", 1, "no_behavioral_knockout_failure")], [], ["fast", "slow"]))

    def test_a_session_that_ended_while_the_interrupted_call_was_leaving_is_taken_over_too(self):
        # The process is interrupted in the trial of wave 1, while the slow leaf's designer still writes. The
        # call is left when that session has ended, and what it answered is not lost: the call that follows
        # starts no runner, and tries every file once.
        parts = {"fast": {"files": both("fast")}, "slow": {"after": "tried-baseline-1.json", "files": both("slow")}}
        project = self.project(*parts)
        first = project.design(parts, job=True, quick=True, stops=KeyboardInterrupt, holds=writing("slow"),
                               then={("tried", "baseline-1.json"): interrupt})
        self.assertEqual(first.watch.late, [])
        self.assertIsInstance(first.raised, KeyboardInterrupt)
        self.assertLess(first.watch.at("tried", "baseline-1.json"), first.watch.at("ran", "round-1/slow"))
        self.assertEqual(first.watch.told("ran", "round-1/slow"), ("completed", False))
        self.assertEqual([which for what, which, *_ in first.watch.seen if what == "commit"], ["1"])  # nothing was accepted
        second = project.design(parts, job=True, quick=True)
        self.assertEqual((second.sessions, second.call.counts()), ([], {"taken_over": 2, "ran": 0}))
        self.assertEqual(sorted(name for _, files in second.trials for name in files), self.FILES)
        self.assertEqual((second.accepted, [path for path, _, _ in second.rejected], second.failures),
                         (["fast/test_good.py", "slow/test_good.py"], ["fast/test_weak.py", "slow/test_weak.py"], []))

    def test_a_later_rounds_session_is_taken_over_though_the_waves_of_the_round_before_fell_otherwise(self):
        # Two rounds. In the first call the leaf b's designer ends first, so round 1 settles b's file, then a's;
        # round 2 asks the leaf a to correct the file its trial refused, that session completes, and the process
        # is interrupted. In the call that follows the sessions of round 1 are taken over: they end at once, and
        # here a's is settled first. What round 2's session is told of the files round 1 accepted (the paths
        # that are taken) is in the order of the round's sessions, whichever designer ended first, so the
        # session is asked the same in both calls, has the same key, and is taken over too.
        parts = {"a": {"after": "trial-baseline-1.json", "files": both("a")}, "b": {"files": {"test_good.py": good("b")}}}
        project = self.project(*parts)
        first = project.design(parts, rounds=2, job=True, quick=True, stops=KeyboardInterrupt, holds=writing("a"),
                               then={("waited", "3"): interrupt})  # the round's third wait: round 2's session has ended
        second = project.design(parts, rounds=2, job=True, quick=True,
                                holds={("ran", "round-1/b"): ("trial", "baseline-1.json")})
        self.assertEqual((first.watch.late, second.watch.late), ([], []))
        self.assertIsInstance(first.raised, KeyboardInterrupt)
        self.assertEqual(first.watch.told("ran", "round-2/a"), ("completed", False))
        # The waves of round 1 fell otherwise in the two calls.
        self.assertEqual(([files for _, files in first.trials], [files for _, files in second.trials]),
                         ([["b/test_good.py"], ["a/test_good.py", "a/test_weak.py"]],
                          [["a/test_good.py", "a/test_weak.py"], ["b/test_good.py"]]))
        asked = [{name: value for name, value in found.watch.told("run", "round-2/a")[0].items()
                  if name != "session_seconds"} for found in (first, second)]
        self.assertEqual(asked[0]["existing_paths"], [FOLDER + "a/test_good.py", FOLDER + "b/test_good.py"])
        self.assertEqual(asked[0], asked[1])
        self.assertRegex(first.watch.told("key", "round-2/a")[0] or "no key", "^[0-9a-f]{64}$")
        self.assertEqual(first.watch.told("key", "round-2/a")[0], second.watch.told("key", "round-2/a")[0])
        # No runner was started in the call that follows: the sessions of both rounds were taken over.
        self.assertEqual((second.sessions, second.call.counts()), ([], {"taken_over": 3, "ran": 0}))
        self.assertIsNone(second.raised)
        self.assertEqual((second.accepted, [path for path, _, _ in second.rejected]),
                         (["a/test_good.py", "b/test_good.py"], ["a/test_weak.py"]))

    @unittest.skipIf(os.geteuid() == 0, "the administrator opens a file whatever its mode")
    def test_the_first_calls_trials_and_tree_are_neither_read_nor_written_by_the_call_that_follows(self):
        found = self.designs()
        # While the second call worked, the records of the first call's two trials and its tree with its
        # repository could not be opened (designs): it returned, so it opened none of them. And nothing the first
        # call left has changed since; the one thing added is the mark that it ended, which the call that took
        # its sessions over writes when it has its own result.
        self.assertIsNone(found.second.raised)
        self.assertEqual(sorted(set(found.after) - set(found.before)), [design_sessions.ENDED])
        self.assertEqual({name: value for name, value in found.after.items() if name != design_sessions.ENDED}, found.before)
        self.assertLessEqual({"baseline-1.json", "baseline-1-w2.json", "round-1/fast/session.json",
                              "round-1/slow/runner/run.json",
                              "round-1/slow/workspace/" + FOLDER + "slow/test_good.py"}, set(found.before))



class LimitTests(Designs):
    """The time a session is given that starts when a settling has ended: design() says that no session starts
    after the time rounds start in (``start_by``), a finishing one included, and a session is told the limit it
    runs under (its payload's ``session_seconds``), which is what is left of that time when the limit is less.

    The clock is the test's own (Clock): the design begins at 0 s with 600 s for its rounds to start in, and the
    trial of the first wave, a settling that lasts, moves the clock while a session waits for the tree."""

    WINDOW = 600
    FINISH = "round-1/stopped/finish"
    STOPPED = {"fast": {"files": {"test_good.py": good("fast")}},
               "stopped": {"after": "trial-baseline-1.json", "ends": True, "files": {"test_good.py": good("stopped")}}}
    QUEUED = {leaf: {"files": {"test_good.py": good(leaf)}} for leaf in ("first", "second", "third")}
    PAIR = {leaf: {"files": {"test_good.py": good(leaf)}} for leaf in ("first", "second")}

    def design(self, parts, lasts, **staging):
        """A design of ``parts`` whose first wave's trial takes ``lasts`` seconds of the design's clock; what
        is noted of a session's start is that clock's time since the design began."""
        clock = Clock()
        found = self.project(*parts).design(
            parts, quick=True, clock=clock, start_by=clock.began + self.WINDOW, deadline=clock.began + 3000,
            then={("trial", "baseline-1.json"): lambda: setattr(clock, "moved", float(lasts))}, **staging)
        found.starts = {which: (at - clock.began, limit) for what, which, at, limit in (
            item for item in found.watch.seen if item[0] == "start")}
        return found

    def test_a_finishing_session_is_told_the_time_that_is_left_when_it_starts(self):
        # The session is asked for while wave 1 is tried, and the trial takes 400 s once that session's runner
        # has started: it starts at 0 s, with the whole time rounds start in (it copies the round's copy of the
        # tree). Where no copy can be kept it waits for the settling: it starts at 400 s, with 200 s left.
        for unkept, at in ((False, 0.0), (True, 400.0)):
            found = self.design(self.STOPPED, 400, unkept=unkept, holds={
                **writing("stopped"), ("trial", "baseline-1.json"): ("run" if unkept else "start", self.FINISH)})
            self.assertEqual(found.watch.late, [], unkept)
            self.assertEqual({which: found.starts[which] for which in ("round-1/fast", "round-1/stopped")},
                             {"round-1/fast": (0.0, 600.0), "round-1/stopped": (0.0, 600.0)}, unkept)
            started, limit = found.starts[self.FINISH]
            self.assertEqual(started, at, unkept)
            told = next(run["payload"]["session_seconds"] for run in found.sessions if run["payload"]["drafts"])
            self.assertEqual((limit, told), (self.WINDOW - started, int(self.WINDOW - started)), unkept)

    def test_no_finishing_session_starts_after_the_time_rounds_start_in(self):
        # No copy of the tree can be kept, and the trial takes 700 s: when the tree stands still again, the time
        # rounds start in is over.
        found = self.design(self.STOPPED, 700, unkept=True,
                            holds={**writing("stopped"), ("trial", "baseline-1.json"): ("run", self.FINISH)})
        self.assertEqual(found.watch.late, [])
        self.assertEqual({which: started for which, (started, _) in found.starts.items() if started >= self.WINDOW}, {})
        self.assertEqual([run["leaf"] for run in found.sessions if run["payload"]["drafts"]], [])
        # The leaf keeps the failure of its first session, and the round what the other leaf wrote.
        self.assertEqual([item["status"] for item in found.failures if not item.get("finishing")], ["failed"])
        self.assertEqual(found.accepted, ["fast/test_good.py"])

    def test_a_first_session_that_waited_for_a_worker_waits_for_no_settling_and_is_told_the_time_that_is_left(self):
        # One worker for three leaves: when the first leaf's session has ended and its wave is to be settled, the
        # third still waits for the worker, so the round keeps a copy of the tree. The second leaf's session is
        # asked for then and goes on when the trial of wave 1 has begun, which goes on when that session's
        # runner has started: it starts at 0 s, with the whole time, though the trial takes 400 s. The third
        # one's is asked for when the second has ended, and goes on when that trial has returned, at 400 s.
        found = self.design(self.QUEUED, 400, policy=ONE, holds={
            ("run", "round-1/second"): ("trial", "baseline-1.json"), ("trial", "baseline-1.json"): ("start", "round-1/second"),
            ("run", "round-1/third"): ("tried", "baseline-1.json")})
        watch = found.watch
        self.assertEqual(watch.late, [])
        self.assertLess(watch.at("start", "round-1/second"), watch.at("tried", "baseline-1.json"))
        self.assertEqual(found.starts, {"round-1/first": (0.0, 600.0), "round-1/second": (0.0, 600.0),
                                        "round-1/third": (400.0, 200.0)})
        self.assertEqual({run["leaf"]: run["payload"]["session_seconds"] for run in found.sessions},
                         {"first": 600, "second": 600, "third": 200})


    def test_the_session_a_worker_took_as_the_first_wave_fell_due_waits_for_no_settling(self):
        # One worker for two leaves: a round with one session more than it has workers. The second leaf's
        # session gets the worker when the first leaf's has ended, which is when the round's first wave is to be
        # settled: its worker has it then (the round goes on when it has been asked for), and it has not asked
        # for its copy of the tree. The round keeps a copy for it, the session copies that one when the trial
        # has begun, and starts at 0 s with the whole time, whether the settling takes 400 s or 700 s, which
        # is past the time rounds start in. (Before, the round asked whether a session still waited for a worker:
        # this one did not, no copy was kept, and it started when the settling had ended, with 200 s, or not at all.)
        for lasts in (400, 700):
            found = self.design(self.PAIR, lasts, policy=ONE, holds={
                ("waited", "1"): ("run", "round-1/second"), ("run", "round-1/second"): ("trial", "baseline-1.json"),
                ("trial", "baseline-1.json"): ("start", "round-1/second")})
            watch = found.watch
            self.assertEqual(watch.late, [], lasts)
            self.assertEqual([item[:2] for item in watch.seen if item[0] in ("copy", "keep", "copied")],
                             [("copy", "round-1/first"), ("keep", "tree"), ("copied", "round-1/second")], lasts)
            self.assertLess(watch.at("run", "round-1/second"), watch.at("keep", "tree"))
            self.assertLess(watch.at("trial", "baseline-1.json"), watch.at("copied", "round-1/second"))
            self.assertLess(watch.at("start", "round-1/second"), watch.at("tried", "baseline-1.json"))
            self.assertEqual(found.starts, {"round-1/first": (0.0, 600.0), "round-1/second": (0.0, 600.0)}, lasts)
            # Both files are accepted, as without waves, and the kept copy is gone.
            self.assertEqual((found.accepted, found.rejected, found.failures, found.kept),
                             (["first/test_good.py", "second/test_good.py"], [], [], False), lasts)
        plain = self.design(self.PAIR, 400, waves=False, policy=ONE)
        self.assertEqual((plain.starts, plain.accepted, plain.rejected, plain.failures),
                         (found.starts, found.accepted, found.rejected, found.failures))


class WorkerTests(Designs):
    """A round with fewer workers than sessions (the policy's runner_workers): a first session starts when a
    worker is free, and in a design with waves that is when a session has ended, which is when a wave is
    settled. Such a session waits for no settling: when the round's first wave is to be settled and is not
    its last, the round keeps a copy of the tree as it found it, and the sessions that start from then on copy
    that one, whatever is being settled. So such a session is asked, and starts from, what
    the round found, as every session of the round: it holds no designed file of the round (no candidate, and
    no file a wave before it accepted), it is told what it is told without waves, and the design ends as it
    ends without waves. The kept copy is gone when the round is over."""

    PARTS = {"first": {"files": both("first")}, "second": {"files": both("second")},
             "third": {"files": {"test_good.py": good("third")}}}

    def designs(self):
        def make():
            # The second leaf's session is asked for when the first leaf's has ended. It goes on when the trial
            # of wave 1 has begun, and that trial goes on when the session's runner has started: the session
            # starts while the wave is tried. It returns when the wave has committed what it accepted, so the
            # third leaf's session is asked for after that; it starts while wave 2 (the second leaf's files)
            # is tried, as the second did with wave 1.
            # (Both designs as the design call of a job, two jobs of one project: each session has its key.)
            project = self.project(*self.PARTS)
            waved = project.design(self.PARTS, policy=ONE, job="waved", holds={
                ("run", "round-1/second"): ("trial", "baseline-1.json"),
                ("trial", "baseline-1.json"): ("start", "round-1/second"),
                ("ran", "round-1/second"): ("commit", "2"),
                ("run", "round-1/third"): ("trial", "baseline-1-w2.json"),
                ("trial", "baseline-1-w2.json"): ("start", "round-1/third")})
            return waved, project.design(self.PARTS, waves=False, policy=ONE, job="plain")
        return self.staged("workers", make)

    def test_a_session_that_waited_for_a_worker_copies_the_kept_tree_while_a_wave_is_tried(self):
        waved, plain = self.designs()
        watch = waved.watch
        self.assertEqual(watch.late, [])
        self.assertEqual(waved.trials, [("baseline-1.json", ["first/test_good.py", "first/test_weak.py"]),
                                        ("baseline-1-w2.json", ["second/test_good.py", "second/test_weak.py"]),
                                        ("baseline-1-w3.json", ["third/test_good.py"])])
        # One copy of the tree was kept, made of the design's tree at rest at the commit the round began at,
        # before the candidates of the first wave were committed there: it holds no designed file.
        self.assertEqual([item[1:] for item in watch.seen if item[0] == "keep"], [("tree", waved.project.commit, [], [])])
        self.assertLess(watch.at("keep", "tree"), watch.at("commit", "1"))
        # The first session, which had a worker at once, copied the design's tree, as it was then.
        self.assertEqual(watch.told("copy", "round-1/first"), (waved.project.commit, [], []))
        self.assertLess(watch.at("copy", "round-1/first"), watch.at("keep", "tree"))
        # The second and the third copied the kept one, and started, while a wave was being tried: the second
        # while the first leaf's candidates lay in the tree, the third when the tree held what wave 1 accepted.
        copies = [item[:2] for item in watch.seen if item[0] in ("copy", "copied")]
        self.assertEqual(copies, [("copy", "round-1/first"), ("copied", "round-1/second"), ("copied", "round-1/third")])
        for leaf, name in (("second", "baseline-1.json"), ("third", "baseline-1-w2.json")):
            self.assertEqual(watch.told("copied", "round-1/" + leaf), ([],), leaf)
            self.assertLess(watch.at("trial", name), watch.at("copied", "round-1/" + leaf), leaf)
            self.assertLess(watch.at("copied", "round-1/" + leaf), watch.at("start", "round-1/" + leaf), leaf)
            self.assertLess(watch.at("start", "round-1/" + leaf), watch.at("tried", name), leaf)
        self.assertEqual(watch.told("commit", "2")[1], ["first/test_good.py"])
        self.assertLess(watch.at("commit", "2"), watch.at("run", "round-1/third"))
        self.assertLess(watch.at("run", "round-1/third"), watch.at("copied", "round-1/third"))
        # The kept copy is gone when the round is over, and a design without waves keeps none.
        self.assertEqual((waved.kept, plain.kept, [item for item in plain.watch.seen if item[0] in ("keep", "copied")]),
                         (False, False, []))
        # And the design ended as it ends without waves.
        self.same(waved, plain)
        self.assertEqual((waved.accepted, [path for path, _, _ in waved.rejected], waved.failures),
                         (["first/test_good.py", "second/test_good.py", "third/test_good.py"],
                          ["first/test_weak.py", "second/test_weak.py"], []))

    def test_a_session_that_waited_for_a_worker_is_asked_and_starts_as_it_does_without_waves(self):
        waved, plain = self.designs()
        self.assertEqual(waved.watch.late, [])
        for found in (waved, plain):  # one worker: the sessions started one after the other
            self.assertEqual([run["leaf"] for run in found.sessions], ["first", "second", "third"])
        # When the third session copied, the design's tree held a file of its own round (wave 1 had accepted it),
        # and when the second did, the candidates of that wave. Their workspaces hold none of them, nor a
        # directory of them: what the round found.
        self.assertEqual([(run["held"], run["folders"]) for run in waved.sessions], [([], [])] * 3)
        # Each is asked what it is asked without waves: no path is taken, and no refusal is told, though a file
        # of another leaf had been refused, and one accepted, when the third session was asked for (what a
        # round's sessions are asked is made when the round begins).
        self.assertLess(waved.watch.at("commit", "2"), waved.watch.at("run", "round-1/third"))
        for late, plainly in zip(waved.sessions, plain.sessions):
            self.assertEqual((late["held"], late["folders"], self.asked(late)),
                             (plainly["held"], plainly["folders"], self.asked(plainly)), late["leaf"])
            self.assertEqual((late["payload"]["existing_paths"], late["payload"]["feedback"]), ([], []), late["leaf"])
        # And each has the key it has without waves (the same request of the same project to the same runner),
        # wherever the design's tree was when it took the key.
        for leaf in self.PARTS:
            key = waved.watch.told("key", "round-1/" + leaf)[0]
            self.assertRegex(key or "no key", "^[0-9a-f]{64}$")
            self.assertEqual(key, plain.watch.told("key", "round-1/" + leaf)[0], leaf)
        base = git(waved.tree, "rev-parse", waved.project.commit + "^{tree}")
        self.assertEqual([plain.watch.told("key", "round-1/" + leaf)[1] for leaf in self.PARTS], [base] * 3)

    def test_a_session_is_told_as_taken_the_accepted_files_its_workspace_holds(self):
        # Without waves a session's workspace holds the files accepted before its round, and its payload names
        # each of them among the paths that are taken. So it is with waves, for a session that starts late too:
        # what it is told and what it finds are both the round's.
        waved, plain = self.designs()
        for found in (plain, waved):
            self.assertEqual({run["leaf"]: sorted(set(run["held"]) - set(run["payload"]["existing_paths"]))
                              for run in found.sessions}, {"first": [], "second": [], "third": []})

    def test_no_session_starts_once_a_wave_has_stopped_the_design(self):
        # Without waves a trial runs when every session of its round has ended: what stops a design there (the
        # worker's stop, a hold, the loss of the node its trials need, an interrupt) finds no designer queued.
        # With waves it comes while other designers still write and, with fewer workers than sessions, while
        # some have not started. A design that is being left starts none of them: the tree is where the stop
        # found it, at the commit of a wave's candidates, and what such a session writes is no call's.
        parts = {"first": {"files": {"test_good.py": good("first")}},
                 # It still writes when the trial of wave 1 stops the design, and answers then.
                 "second": {"after": "tried-baseline-1.json", "files": {"test_good.py": good("second")}},
                 "third": {"files": {"test_good.py": good("third")}}}
        found = self.project(*parts).design(parts, policy=ONE, quick=True, stops=KeyboardInterrupt,
                                            holds=writing("second"), then={("tried", "baseline-1.json"): interrupt})
        self.assertIsInstance(found.raised, KeyboardInterrupt)
        self.assertEqual(found.watch.late, [])
        # The designer that was writing ended before the design was left (its session is what a later call takes).
        self.assertLess(found.watch.at("tried", "baseline-1.json"), found.watch.at("ran", "round-1/second"))
        self.assertEqual(found.watch.told("ran", "round-1/second"), ("completed", False))
        # The one that waited for the worker was not started, though a copy of the tree was kept for it; and
        # that copy is gone when the design is left. (It was not even asked for: the round takes the sessions
        # that wait for a worker out of the queue. Asked for all the same, it would find the design left and
        # start no runner either, so nothing but this shows that rule.)
        self.assertEqual(sorted(run["leaf"] for run in found.sessions), ["first", "second"])
        self.assertEqual(sorted(which for what, which, *_ in found.watch.seen if what == "run"),
                         ["round-1/first", "round-1/second"])
        self.assertEqual(([item[:2] for item in found.watch.seen if item[0] in ("keep", "copied")], found.kept),
                         ([("keep", "tree")], False))


class LaterRoundTests(Designs):
    """A session of a later round that copies the design's tree after a wave of its own round was settled: its
    copy leaves out the files its round has accepted since, and no others. What the rounds before accepted lies
    in it, as its request says (the paths that are taken) and as without waves."""

    PARTS = {"a": {"files": {"test_good.py": good("a")}},
             "c": {"files": {"test_weak.py": weak("c")}, "again": {"files": {"test_good.py": good("c")}}},
             "d": {"files": {"test_weak.py": weak("d")}, "again": {"files": {"test_good.py": good("d")}}}}

    def test_a_late_session_of_a_later_round_holds_what_the_rounds_before_accepted_and_nothing_of_its_own(self):
        # Round 1 accepts the leaf a's file and refuses those of c and d; round 2 asks c and d again, one worker.
        # No copy of the tree can be kept (its place is taken), so d's session of round 2, which is asked for when
        # c's has ended and goes on when the trial of that round's first wave (c's new file) has begun, waits for
        # that wave and copies the design's tree, which holds a's file and c's then.
        project = self.project(*self.PARTS)
        waved = project.design(self.PARTS, rounds=2, policy=ONE, job="waved", quick=True, unkept=True,
                               holds={("run", "round-2/d"): ("trial", "baseline-2.json")})
        plain = project.design(self.PARTS, waves=False, rounds=2, policy=ONE, job="plain", quick=True)
        watch = waved.watch
        self.assertEqual(watch.late, [])
        self.assertEqual([item[:2] for item in watch.seen if item[0] in ("keep", "copied")], [])
        self.assertLess(watch.at("trial", "baseline-2.json"), watch.at("copy", "round-2/d"))
        self.assertEqual(watch.told("copy", "round-2/d")[1:], ([], ["a/test_good.py", "c/test_good.py"]))
        late, plainly = (next(run for run in found.sessions if run["leaf"] == "d" and run["payload"]["feedback"])
                         for found in (waved, plain))
        # Its workspace: a's file, which round 1 accepted, its own file that round 1 refused (it starts from it),
        # and not c's file of round 2.
        self.assertEqual((late["held"], late["folders"]), ([FOLDER + "a/test_good.py", FOLDER + "d/test_weak.py"],
                                                           [FOLDER[:-1], FOLDER + "a", FOLDER + "d"]))
        self.assertEqual(late["payload"]["existing_paths"], [FOLDER + "a/test_good.py"])
        self.assertEqual((late["held"], late["folders"], self.asked(late)),
                         (plainly["held"], plainly["folders"], self.asked(plainly)))
        self.assertRegex(watch.told("key", "round-2/d")[0] or "no key", "^[0-9a-f]{64}$")
        self.assertEqual(watch.told("key", "round-2/d")[0], plain.watch.told("key", "round-2/d")[0])
        self.same(waved, plain)
        self.assertEqual(waved.accepted, ["a/test_good.py", "c/test_good.py", "d/test_good.py"])


class LeftTests(Designs):
    """A design with waves that is being left: no session of the round starts any more. Not one that waits for
    the tree while the settling that has it is left by an error, and not one that is asked for after the round
    was left by an error that came between two settlings. (A session that waits for a worker: WorkerTests.)"""

    FINISH = "round-1/stopped/finish"

    def parts(self, after):
        """Two leaves: one answers at once; the other's session ends without its answer, a file left, when
        ``after`` has come about, and a finishing session is asked for then."""
        return {"fast": {"files": {"test_good.py": good("fast")}},
                "stopped": {"after": after, "ends": True, "files": {"test_good.py": good("stopped")}}}

    def not_started(self, found):
        """The finishing session was asked for and did not start: no copy of the tree, no runner, and a receipt
        that says what that of a session too late to start says."""
        self.assertIsInstance(found.raised, KeyboardInterrupt)
        self.assertEqual(found.watch.late, [])
        self.assertEqual(found.watch.told("ran", self.FINISH), ("design_deadline", False))
        self.assertEqual([item[:2] for item in found.watch.seen
                          if item[0] in ("copy", "copied", "start") and item[1] == self.FINISH], [])
        self.assertEqual(([run["leaf"] for run in found.sessions if run["payload"]["drafts"]],
                          (found.place / self.FINISH / "workspace").exists()), ([], False))
        self.assertEqual(sorted(run["leaf"] for run in found.sessions), ["fast", "stopped"])

    def stopped_by_the_trial(self, held=(), unkept=True):
        """The finishing session is asked for while the first wave is tried, and that trial stops the design.
        No copy of the tree can be kept for the round (``unkept``), so the session waits for the tree; with one,
        it has started when the trial goes on. ``held``: one more hold (Watch)."""
        parts = self.parts("trial-baseline-1.json")
        found = self.project(*parts).design(
            parts, quick=True, unkept=unkept, stops=KeyboardInterrupt, then={("tried", "baseline-1.json"): interrupt},
            holds={**writing("stopped"), ("trial", "baseline-1.json"): ("run" if unkept else "start", self.FINISH),
                   **dict(held)})
        self.assertLess(found.watch.at("run", self.FINISH), found.watch.at("tried", "baseline-1.json"))
        return found

    def test_a_finishing_session_that_started_while_a_wave_was_tried_ends_as_it_ends_when_that_trial_stops_the_design(self):
        # With the round's copy of the tree the session waited for nothing: it runs when the trial stops the
        # design, ends as it ends before the stop leaves the design (a call that is taken again takes it over),
        # and the round's copy is removed all the same.
        found = self.stopped_by_the_trial(unkept=False)
        self.assertIsInstance(found.raised, KeyboardInterrupt)
        self.assertEqual(found.watch.late, [])
        self.assertEqual(found.watch.told("ran", self.FINISH), ("completed", False))
        self.assertEqual([run["leaf"] for run in found.sessions if run["payload"]["drafts"]], ["stopped"])
        self.assertFalse(found.kept)

    def test_a_finishing_session_that_waits_for_the_tree_does_not_start_when_the_trial_stops_the_design(self):
        self.not_started(self.stopped_by_the_trial())

    def test_the_design_is_said_to_be_left_while_the_settling_that_is_left_still_has_the_tree(self):
        # The same, with the round's thread held where a machine may hold it: after the settling has given the
        # tree back, before the round itself says that the design is left, until the session that waited has
        # had its turn. The settling said it while it still had the tree, so that session found the design left.
        # (Before, only the round said it: a session that ran in between saw the tree free at the commit of the
        # wave's candidates, copied it, and ran to its end.)
        self.not_started(self.stopped_by_the_trial({("leaving", "round"): ("ran", self.FINISH)}))

    def test_a_finishing_session_that_is_asked_for_after_the_round_was_left_does_not_start(self):
        # The design is left between two settlings (what tells its owner where it is, after the first wave,
        # raises the stop): no settling has the tree, so the round's own word is the only one. The other leaf's
        # session still runs then; it ends when the round has said that the design is left, and the session that
        # is to finish its file is asked for after that.
        said = []

        def progress(stage, **told):
            said.append(stage)
            if said.count("designers") == 2:  # said again when a wave is settled and designers still write
                raise KeyboardInterrupt()
        parts = self.parts("left-round")
        found = self.project(*parts).design(parts, quick=True, stops=KeyboardInterrupt, holds=writing("stopped"),
                                            more={"progress": progress})
        watch = found.watch
        self.assertEqual((said, [item[:2] for item in watch.seen if item[0] == "left"]),
                         (["designers", "trial", "designers"], [("left", "round")]))
        self.assertEqual(found.trials, [("baseline-1.json", ["fast/test_good.py"])])
        self.assertLess(watch.at("commit", "2"), watch.at("left", "round"))
        self.assertLess(watch.at("left", "round"), watch.at("run", self.FINISH))
        self.not_started(found)


class LeafSessionsTests(Designs):
    """A leaf with several sessions in one round (it has more original tests to migrate than one session is
    given): what they answer is the leaf's answer in that round, so they are settled together, when the last of
    them has ended, and the waves before that hold the other leaves alone."""

    def test_the_sessions_of_one_leaf_are_settled_together_when_the_last_of_them_has_ended(self):
        # Two original tests of the leaf pair, one to a session: two sessions, the second queued behind the first
        # sessions of both leaves (two workers). The first ends at once and the second gets its worker; the
        # other leaf's session ends when that one has started, and its wave is settled; the second session of
        # the leaf pair ends when the trial of that wave has begun.
        parts = {"pair": {"files": {"test_good.py": good("pair")},
                          "more": {"after": "trial-baseline-1.json", "files": {"test_b2_good.py": good("pair")}}},
                 "other": {"files": {"test_good.py": good("other")}}}
        originals = [{"test": "tests/test_old.py::test_" + name, "reason": "reads a private attribute",
                      "names": ["pair._kept"]} for name in ("one", "two")]
        with patch.object(leaf_test_design, "MAX_MIGRATIONS", 1):
            found = self.project(*parts).design(
                parts, quick=True, policy={**POLICY, "runner_workers": 2}, more={"migrate": {"pair": originals}},
                holds={("ran", "round-1/other"): ("start", "round-1/pair-b2")})
        watch = found.watch
        self.assertEqual(watch.late, [])
        self.assertEqual(sorted(which for what, which, *_ in watch.seen if what == "start"),
                         ["round-1/other", "round-1/pair", "round-1/pair-b2"])
        # The first session of the leaf pair had ended when the first wave was settled: it was not in it.
        self.assertLess(watch.at("ran", "round-1/pair"), watch.at("start", "round-1/pair-b2"))
        self.assertLess(watch.at("start", "round-1/pair-b2"), watch.at("commit", "1"))
        self.assertEqual(found.trials, [("baseline-1.json", ["other/test_good.py"]),
                                        ("baseline-1-w2.json", ["pair/test_b2_good.py", "pair/test_good.py"])])
        # The files of both its sessions were tried in one trial, when the second had ended.
        self.assertLess(watch.at("trial", "baseline-1.json"), watch.at("ran", "round-1/pair-b2"))
        self.assertLess(watch.at("ran", "round-1/pair-b2"), watch.at("trial", "baseline-1-w2.json"))
        self.assertEqual((found.accepted, found.rejected, found.failures),
                         (["other/test_good.py", "pair/test_b2_good.py", "pair/test_good.py"], [], []))


class KeyTests(Designs):
    """The key of a session in a job's design with waves and fewer workers than sessions (design_sessions: the
    key holds the tree the session's workspace is a copy of, which is the tree as the round found it, wherever
    the design's tree is when the session starts)."""

    PARTS = {"first": {"files": both("first")}, "second": {"files": both("second")}}

    def designs(self):
        def make():
            project = self.project(*self.PARTS)
            # The first call: the second leaf's session, asked for when the first leaf's has ended, goes on when
            # wave 1 is settled (what it accepted is committed: the design's tree then stands there until the
            # session has ended), and the process is interrupted when the trial of wave 2 begins: both sessions
            # completed. (Held only until the trial of wave 1 had begun, the session took its key while that wave
            # was settled, and for the moment in which the settling checks the round's commit out before it commits
            # what it accepted the tree read as the round found it: the test's own look at the tree failed by chance.)
            first = project.design(self.PARTS, policy=ONE, job=True, quick=True, stops=KeyboardInterrupt,
                                   holds={("run", "round-1/second"): ("commit", "2")},
                                   then={("trial", "baseline-1-w2.json"): interrupt})
            # The call that follows: the first leaf's session is taken over, so it ends at once, and the round
            # goes on to settle its wave only when the second leaf's session has taken its key.
            second = project.design(self.PARTS, policy=ONE, job=True, quick=True,
                                    holds={("waited", "1"): ("key", "round-1/second")})
            return first, second
        return self.staged("keys", make)

    def test_the_key_of_a_session_that_started_after_a_wave_began_names_the_tree_as_the_round_found_it(self):
        first, second = self.designs()
        watch = first.watch
        self.assertEqual((watch.late, second.watch.late), ([], []))
        self.assertIsInstance(first.raised, KeyboardInterrupt)
        base = git(first.tree, "rev-parse", first.project.commit + "^{tree}")
        # The second leaf's session took its key when wave 1 was settled: the design's tree held what that wave
        # accepted then, and no longer what the round found. Its key is a key all the same (a tree to name),
        # written beside it.
        self.assertLess(watch.at("commit", "2"), watch.at("key", "round-1/second"))
        self.assertLess(watch.at("key", "round-1/second"), watch.at("trial", "baseline-1-w2.json"))
        self.assertEqual(watch.told("key", "round-1/first")[1], base)
        self.assertNotEqual(watch.told("key", "round-1/second")[1], base)
        for leaf in ("first", "second"):
            key = watch.told("key", "round-1/" + leaf)[0]
            self.assertRegex(key or "no key", "^[0-9a-f]{64}$")
            self.assertEqual(json.loads((first.place / "round-1" / leaf / design_sessions.KEY).read_text())["sha256"], key)
        # In the call that follows, the same session takes its key before any wave, the design's tree as the
        # round found it. The key is the same: it names that tree in both calls.
        self.assertEqual(second.watch.told("key", "round-1/second")[1], base)
        self.assertLess(second.watch.at("key", "round-1/second"), second.watch.at("commit", "1"))
        self.assertEqual(watch.told("key", "round-1/second")[0], second.watch.told("key", "round-1/second")[0])

    def test_a_session_that_completed_is_taken_over_however_the_waves_fall_in_the_call_that_follows(self):
        # Without waves every first session of a round copies the tree as the round found it, in the first call
        # and in the one that follows, so a session that completed is taken over. With waves and one worker the
        # second leaf's session copied the tree after wave 1 in the first call, and in the call that follows it
        # takes its key before that wave is settled: the same request, of a session that completed.
        first, second = self.designs()
        self.assertEqual((first.watch.late, second.watch.late), ([], []))
        asked = [{name: value for name, value in found.watch.told("run", "round-1/second")[0].items()
                  if name != "session_seconds"} for found in (first, second)]
        self.assertEqual(asked[0], asked[1])
        self.assertEqual(sorted(run["leaf"] for run in first.sessions), ["first", "second"])
        self.assertIsNone(second.raised)
        # No runner is started for it again.
        self.assertEqual(([run["leaf"] for run in second.sessions], second.call.counts()),
                         ([], {"taken_over": 2, "ran": 0}),
                         "where the design's tree was when the leaf second took its key, in the two calls: %r" % (
                             [found.watch.told("key", "round-1/second")[1] for found in (first, second)],))


class JobDesignTests(frozen.DesignJob):
    """Which jobs design with waves (execution: the design step of a job's freeze)."""

    def test_a_job_in_parallel_mode_that_widens_designs_with_waves_and_no_other_job_does(self):
        # One job up to its design step, and that step with each setting of parallel mode. The design itself
        # only says how it was asked, and accepts nothing: the step is then taken again as often as it is asked.
        config, _ = self.design_job()
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        asked = []

        def designed(*given, **named):
            asked.append((named.get("waves"), named.get("together")))
            return [], [], [], None
        modes = (None, {"enabled": True, "widen": False}, {"enabled": False, "widen": True}, {"enabled": True, "widen": True})
        with patch.object(leaf_test_design, "design_tests", designed):
            for mode in modes:
                strategy = {**config["strategy"], **({} if mode is None else {"parallel": mode})}
                self.assertEqual(invoke({**config, "strategy": strategy}, "design_leaf_tests")["outcome"], "done", mode)
        # Only parallel mode with widen tries a round's files as their designers end, and leaves the run of the
        # accepted files together to the capture that follows; every other job designs as before.
        self.assertEqual(asked, [(False, True), (False, True), (False, True), (True, False)])


if __name__ == "__main__":
    unittest.main()
