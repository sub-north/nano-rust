# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The rules a designed file obeys before it runs, as the module the test design applies and as the
program a designer runs on its drafts. No model, and nothing of a job."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import design_static, leaf_test_design, performance, scenarios

FOLDER = "tests/nanolize_contracts/extra/"
GOOD = "import extra\n\n\ndef test_export():\n    assert extra.export(2) == '4'\n"
PRIVATE = "import extra\n\n\ndef test_hidden():\n    assert extra._x\n"
SCENARIO = ("import extra\n\n\ndef scenario_two():\n    return extra.export(2)\n\n\n"
            "def scenario_given(value):\n    return extra.export(value)\n")


# A test file of a project ``pkg``: what its tests do with time, and with what the project hides.
CLOCKS = """import argparse
import datetime
import threading
import time
import unittest
from unittest import mock

import pytest

import contrib
import fake
import pkg
from helpers import BarFactory
from pkg import Bar, Limiter, Monitor, core
from pkg import retry as retry_module
from pkg.limits import Limiter as Second

NOW = 1577836800.0


class Timer:
    \"\"\"A simulated clock of the tests.\"\"\"
    def __init__(self):
        self._now = 0.0

    def time(self):
        return self._now

    def sleep(self, seconds):
        self._now += seconds


class FakeEvent(threading.Event):
    def wait(self, timeout=None):
        return True


class Stream:
    def write(self, text):
        self._written = text


class Fast(Bar):
    def __init__(self):
        super().__init__()
        self._time = lambda: 0


class Stub:
    def time(self):
        return 5


def frozen():
    return 5


def fake_clock():
    return 5


def stamp():
    return 1577836800.0


def out_of_time():
    raise TimeoutError


def timed(bar, timer):
    bar._time = timer.time
    bar._sleep = timer.sleep
    bar.start = bar._time()


def hidden(bar):
    return bar._impl


@pytest.fixture
def fast():
    Monitor._test["time"] = time.time
    Monitor._test["Event"] = FakeEvent
    yield
    Monitor._test.clear()


@pytest.fixture(autouse=True)
def clean():
    Bar._instances = set()


def test_through_a_helper():
    timer = Timer()
    bar = Bar()
    timed(bar, timer)
    timer.sleep(3)
    assert bar.rate == 0


def test_reads_a_private_clock():
    assert hidden(Bar())._impl._clock.now() == 0


def test_calls_a_private_sleep():
    Bar()._sleep(2)


def test_through_a_fixture(fast):
    assert Monitor().alive


def test_gives_a_private_name_a_time_source():
    bar = Bar()
    bar._hook = fake.sleep
    bar._last_time = time.time()


def test_gives_a_public_name_a_time_source():
    bar = Bar()
    bar.wait = fake.sleep
    bar.sleep = lambda seconds: None
    bar.source = Timer()


def test_replaces_the_modules_clock(monkeypatch):
    monkeypatch.setattr(pkg.core, "time", fake)
    monkeypatch.setattr("pkg.core._sleep", lambda seconds: None)
    with mock.patch("pkg.core.perf_counter"), mock.patch.object(Bar, "_now", return_value=3):
        Bar().run()
    with mock.patch.multiple(pkg.core, sleep=fake.sleep, limit=3):
        Bar().run()
    setattr(Bar, "_timer", None)


@mock.patch("time.sleep")
def test_replaces_the_clock_of_the_library(sleep, monkeypatch):
    time.sleep = lambda seconds: None
    threading._sleep = frozen
    monkeypatch.setattr(time, "perf_counter", frozen)
    monkeypatch.setattr(threading, "_sleep", frozen)
    monkeypatch.setattr(core.time, "monotonic", frozen)
    monkeypatch.setattr(pkg.net.asyncio, "sleep", fake.sleep)
    pkg.core.time.sleep = frozen
    with mock.patch("threading._sleep"), mock.patch.object(time, "monotonic", return_value=3), \
            mock.patch("pkg.core.time.sleep"), mock.patch("pkg.net.asyncio.sleep"), \
            mock.patch("pkg.worker.threading.Timer"), mock.patch("pkg.core.timeit.default_timer", side_effect=[0, 1]), \
            mock.patch("pkg.core.sched.time"), mock.patch("pkg.core.selectors.time"), mock.patch("pkg.core.signal.sleep"):
        Bar().run()
    with mock.patch("pkg.core.dt.datetime"), mock.patch("pkg.log.time_mod.time", frozen):
        Bar().run()


def test_puts_a_helper_inside(monkeypatch):
    bar = Bar()
    bar._out = Stream()
    monkeypatch.setattr(Monitor, "_event", FakeEvent)


def test_a_class_of_the_project(arg):
    Fast().run()


class TestMethods(unittest.TestCase):
    def setUp(self):
        self.bar = Bar()
        self.bar._timer = None
        self._clock_checked = 3

    def helper(self):
        return self.bar._clock

    def test_set_up(self):
        assert self.bar

    def test_helper(self):
        assert self.helper() and self._clock_checked


def test_sleeps_for_real():
    start = time.time()
    time.sleep(0.01)
    time.monotonic()
    assert Bar().elapsed >= 0 and start


def test_public_names_only():
    timer = Timer()
    bar = Bar(interval=0.1, clock=timer.time, sleep=timer.sleep)
    timer.sleep(3)
    assert bar.n == 0 and timer._now == 3


def test_sets_options():
    bar = Bar()
    bar.sleep = 0.1
    bar.created = time.time()
    bar._timeout = 3
    bar._times = 2
    bar._timestamp = 5
    bar._time_format = "%H:%M"
    bar._sleep_interval = 0
    bar.out = Stream()
    assert Bar._lock is None and threading._sleep and bar._now_playing is None and bar._time_series == []


def test_own_state(monkeypatch):
    stream = Stream()
    stream._written = ""
    Timer._now = 0
    monkeypatch.setenv("TIME", "1")
    monkeypatch.setattr(pkg, "timeout", 3)
    monkeypatch.setattr(pkg, "_cache", {})
    monkeypatch.setattr(pkg, "sleep", 0.5)
    setattr(Bar(), "time", 5)
    with mock.patch.multiple(pkg.core, sleep=0, limit=3):
        pass
    assert stream._written == "" and Bar()._written is None


def test_stated():
    assert Bar()._stated_clock


def test_assigns_the_modules_clock():
    core.time = frozen
    pkg.core.sleep = mock.Mock(return_value=None)
    core.now = Stub()
    core.datetime = Stub


@mock.patch("pkg.core.datetime")
def test_replaces_the_modules_datetime(moment):
    Bar().run()


def test_a_listed_class(monkeypatch):
    limiter = Limiter()
    limiter.clock = fake_clock
    limiter.sleep = fake.sleep
    monkeypatch.setattr(limiter, "now", frozen)
    second = Second()
    second.clock = fake_clock
    job = pkg.make()
    job.sleep = fake.sleep
    with mock.patch("pkg.Limiter.now"), mock.patch.object(Limiter, "now", return_value=3):
        limiter.wait()


@mock.patch("pkg.retry.time")
def test_a_module_named_like_a_listed_function(moment, monkeypatch):
    monkeypatch.setattr(retry_module, "sleep", fake.sleep)
    monkeypatch.setattr("pkg.retry.sleep", frozen)
    pkg.retry.now = frozen


def test_hands_a_clock_in(options, monkeypatch):
    args = argparse.Namespace()
    args.sleep = fake.sleep
    args._clock = frozen
    setattr(args, "time", frozen)
    sink = mock.Mock()
    sink._timer = frozen
    options.sleep = fake.sleep
    options.clock = frozen
    monkeypatch.setattr(options, "sleep", fake.sleep)
    pkg.run(args, options, sink)


def test_an_object_that_a_factory_made(monkeypatch):
    bar = BarFactory()
    bar._time = lambda: 0
    monkeypatch.setattr(bar, "_sleep", lambda seconds: None)
    plug = contrib.FancyBar()
    plug._clock = lambda: 5


def test_keeps_times(step, other, monkeypatch):
    bar = Bar()
    assert bar._start_time <= time.time() and bar._last_time is None and bar._first_time
    bar._start_time = 5
    bar.time = time.time()
    bar.now = bar.start + 3
    bar.time += step
    pause = 0.2
    started = time.time()
    bar.sleep = pause
    core.sleep = pause
    core.now = started
    bar.time = datetime.datetime(2020, 1, 1)
    bar.now = float("1.5")
    bar.sleep = datetime.timedelta(seconds=1)
    bar.timer = threading.Timer(0.01, bar.stop)
    bar.time = stamp()
    bar.time = step
    for moment in (1.0, 2.0):
        bar.time = moment
    first, wait = 1.0, 0.1
    bar.time, bar.sleep = first, wait
    delay: float = 0.1
    bar.sleep = delay
    bar.time = other.time
    bar.now = NOW
    core.time = -1
    core.sleep = None
    core.now = 5 if step else NOW
    monkeypatch.setattr(core, "now", NOW)
    monkeypatch.setattr(bar, "sleep", delay)
    monkeypatch.setattr(Bar, "sleep", -1)
    bar._target_ = Stream
    with mock.patch.object(core, "read_at_run_time", side_effect=frozen), mock.patch.object(core, "_side", out_of_time):
        bar.run()


def test_gives_a_stand_in_through_a_variable(other):
    fake_time = mock.Mock(return_value=5)
    core.time = fake_time
    timer = Timer()
    tick = timer.time
    core.now = tick
    chosen = None
    chosen = frozen
    core.sleep = chosen
    pkg.core.clock = other.clock if other else CLOCKS["frozen"]


def test_a_class_of_its_own():
    class Box:
        pass

    box = Box()
    setattr(box, "clock", frozen)
    setattr(Box, "_now", frozen)
    box._sleep = fake.sleep
"""


class DesignStaticTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        (self.workspace / FOLDER).mkdir(parents=True)
        (self.workspace / ".nanolize").mkdir()
        (self.workspace / design_static.SCRIPT).write_text(design_static.script())
        (self.workspace / design_static.SETTINGS).write_text(design_static.settings(FOLDER, {"requests"}))

    def write(self, name, content):
        (self.workspace / FOLDER / name).write_text(content)
        return FOLDER + name

    def run_program(self, *paths):
        """The program as a designer runs it: in its workspace, with an interpreter that sees no nanolize."""
        done = subprocess.run([sys.executable, "-I", design_static.SCRIPT, *paths], cwd=self.workspace,
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.stderr, "")
        return done.returncode, done.stdout.splitlines()

    def test_the_module_needs_nothing_but_the_standard_library_and_an_older_interpreter_reads_it(self):
        source = design_static.script()
        self.assertEqual(source, Path(design_static.__file__).read_text())
        module = ast.parse(source, feature_version=(3, 8))  # the project's interpreter may be an older one
        imported = {alias.name.split(".")[0] for node in ast.walk(module) if isinstance(node, ast.Import) for alias in node.names}
        self.assertEqual(imported, {"ast", "inspect", "io", "json", "os", "re", "sys"})
        self.assertFalse([node for node in ast.walk(module) if isinstance(node, ast.ImportFrom)])
        # What an older interpreter lacks is asked for, never assumed: no pattern node is named, and an
        # expression is written out by ast.unparse only where there is one.
        self.assertNotIn("ast.Match", source)
        self.assertNotIn("ast.unparse(", source)
        base = ast.parse("class Cases(unittest.TestCase):\n    pass\n").body[0].bases[0]
        with patch.object(ast, "unparse", None):
            self.assertEqual(design_static._written(base), "unittest.TestCase")
            self.assertEqual(design_static._written(ast.parse("make()()").body[0].value), "")
            self.assertEqual(design_static.collected(ast.parse("class Cases(unittest.TestCase):\n    pass\n")), {"Cases"})
            self.assertEqual(design_static.static_reasons(PRIVATE), ["private_name", "names: extra._x"])

    def test_the_test_design_applies_these_rules_and_no_others_before_a_run(self):
        for name, rule in (("_static_reasons", design_static.static_reasons), ("_collected", design_static.collected),
                           ("_count_functions", design_static.count_functions),
                           ("_scenario_functions", design_static.scenario_functions),
                           ("_usable_scenarios", design_static.usable_scenarios),
                           ("_refused_import", design_static.refused_import)):
            self.assertIs(getattr(leaf_test_design, name), rule, name)
        # The functions of a benchmark file: the design's function also takes the file's language, and a file of
        # another language than Python is its generator's to read. A Python file is read by the rule of this
        # module and by nothing else: its text goes to the rule as it is, and what the rule gives comes back.
        text, read = "def bench_one():\n    pass\n", object()
        with patch.object(design_static, "benchmark_functions", return_value=read) as rule:
            self.assertIs(leaf_test_design._benchmark_functions(text), read)
        rule.assert_called_once_with(text)
        for name in ("FORBIDDEN_IMPORTS", "FORBIDDEN_CALLS_TEXT", "MAX_CONTENT_BYTES", "MAX_NAME", "MAX_NAMED"):
            self.assertIs(getattr(leaf_test_design, name), getattr(design_static, name), name)
        self.assertIs(scenarios.case_name, design_static.case_name)
        self.assertEqual((scenarios.MAX_CASE_NAME, scenarios.CASE_NAME), (design_static.MAX_CASE_NAME, design_static.CASE_NAME))
        # A scenario file: the design's gate is its path and what this module says of its text.
        test = {"path": FOLDER + "scenario_export.py", "content": SCENARIO.replace("extra.export(2)", "extra._hidden(2)")}
        self.assertEqual(leaf_test_design._scenario_reasons(test, "extra", self.workspace, set()),
                         design_static.scenario_reasons(test["content"]))
        self.assertEqual(design_static.scenario_reasons(test["content"]),
                         ["private_name", "names: extra._hidden", "invalid_scenario_function",
                          "scenario_given has parameters other than tmp_path"])

    def test_the_program_says_of_a_draft_what_the_harness_would_refuse_it_for(self):
        good, private = self.write("test_export.py", GOOD), self.write("test_hidden.py", PRIVATE)
        # A module of the project that is named like a library is no forbidden import: the settings name it.
        own = self.write("test_own.py", "import requests\nimport socket\n" + GOOD)
        scenario = self.write("scenario_export.py", SCENARIO)
        code, lines = self.run_program(good, private, own, "./" + scenario)
        self.assertEqual(code, 1)
        self.assertEqual(lines[:-1], [
            good + ": passes the rules before a run",
            private + ": REFUSED before it would run",
            "    " + ": ".join(leaf_test_design._static_reasons(PRIVATE)),
            own + ": REFUSED before it would run",
            "    forbidden_import: imports: socket",
            "./" + scenario + ": passes the rules before a run",
            "    goes on without scenario_given, which has parameters other than tmp_path: the harness takes it out of the file"])
        self.assertIn("say nothing of what only a run shows", lines[-1])
        # Nothing refused: the exit status says so.
        self.assertEqual(self.run_program(good)[0], 0)
        self.assertEqual(self.run_program()[0], 2)  # and no file is a usage error
        # A path is read from the workspace however it is written and wherever the program is run. (Before:
        # compared as it was written, so a file in its place was told to be written "directly in" its directory
        # when it was named by an absolute path, by a path with a step back, or from inside its directory.)
        for path in (str(self.workspace / good), "tests/../" + good, "./" + good):
            self.assertEqual(self.run_program(path), (0, [path + ": passes the rules before a run", lines[-1]]), path)
        inside = subprocess.run([sys.executable, "-I", "../../../" + design_static.SCRIPT, "test_export.py", "test_hidden.py"],
                                cwd=self.workspace / FOLDER, capture_output=True, text=True, timeout=120)
        self.assertEqual((inside.returncode, inside.stdout.splitlines()[:3], inside.stderr),
                         (1, ["test_export.py: passes the rules before a run", "test_hidden.py: REFUSED before it would run",
                              "    private_name: names: extra._x"], ""))
        # A file that is none a designer may answer with: its name, its place, its size.
        elsewhere = self.workspace / "tests/test_export.py"
        elsewhere.write_text(GOOD)
        (self.workspace / FOLDER / "helper.py").write_text(GOOD)
        big = self.write("test_big.py", "#" * (design_static.MAX_CONTENT_BYTES + 1))
        code, lines = self.run_program("tests/test_export.py", FOLDER + "helper.py", big, FOLDER + "test_absent.py")
        self.assertEqual((code, [line for line in lines if line.startswith("    ")]), (1, [
            "    invalid_path: write the file directly in " + FOLDER,
            "    invalid_path: a designed file is named test_<name>.py, or scenario_<name>.py for a scenario file, with "
            "lowercase letters, digits and underscores",
            "    too_large: a file holds at most 65536 bytes", "    unreadable: FileNotFoundError"]))

    def test_the_program_names_what_a_file_reads_from_the_project_by_a_name_only_known_when_it_runs(self):
        # The one rule of the external contract that needs nothing but the file and the contract's names. Before,
        # the program said nothing of the contract: of eight files of one series that were refused for it, seven
        # were refused for such a read, each of a leaf that had another file accepted, so no designer read why.
        reads = lambda content, external=(): design_static.dynamic_reads(content, {"pkg", "extra"}, external)
        dynamic = ("import pkg\nimport pkg.core as core\nfrom pkg import limits, Bar\nimport json\n\n\n"
                   "def test_reads():\n    name = 'run'\n    assert getattr(core, name)\n    assert hasattr(pkg, name)\n"
                   "    assert vars(limits)\n    assert Bar.__dict__['x']\n    assert getattr(core, 'run')\n"
                   "    assert getattr(json, name)\n    assert vars(json)\n")
        self.assertEqual(reads(dynamic), ["getattr(pkg.core, ...)", "hasattr(pkg, ...)", "vars(pkg.limits)", "pkg.Bar.__dict__"])
        # What the contract lists stands for its members: a read from a listed name, or from a member of one, is none.
        self.assertEqual(reads(dynamic, {"pkg.Bar", "pkg.core"}), ["hasattr(pkg, ...)", "vars(pkg.limits)"])
        self.assertEqual(reads(dynamic, {"pkg"}), [])
        # A name the file binds in another way is not followed (the harness follows more, never less), and a file
        # that does not parse reads nothing.
        shadowed = "import pkg\n\n\ndef test_reads(pkg):\n    assert getattr(pkg, 'a' + 'b')\n"
        self.assertEqual((reads(shadowed), reads("def broken(:\n")), ([], []))
        # Whatever it names, the harness refuses for the contract: the gate reads the same file with the same names.
        for content, external in ((dynamic, ()), (dynamic, {"pkg.Bar", "pkg.core"}), (dynamic, {"pkg"}), (shadowed, ())):
            refused = leaf_test_design._contract_reasons(content, {"pkg", "extra"}, sorted(external))
            self.assertEqual(bool(reads(content, external)), "(dynamic attribute)" in " ".join(refused), (external, refused))
        # The program is told the project's names and where the contract's names are, and refuses a draft for it.
        (self.workspace / ".nanolize/external-names.txt").write_text("extra.export\n")
        (self.workspace / design_static.SETTINGS).write_text(design_static.settings(
            FOLDER, {"requests"}, (), {"extra"}, ".nanolize/external-names.txt"))
        good = self.write("test_export.py", GOOD)
        guess = self.write("test_guess.py", GOOD + "    assert getattr(extra, 'ex' + 'port')\n")
        code, lines = self.run_program(good, guess)
        self.assertEqual((code, lines[:3]), (1, [good + ": passes the rules before a run", guess + ": REFUSED before it would run",
                                                 "    outside_external_contract: getattr(extra, ...): an attribute of a project name "
                                                 "that is read by a name only known when the file runs (getattr or hasattr with a name "
                                                 "that is not written out, vars(), __dict__) is covered by the external contract only "
                                                 "where it is read from a listed name"]))
        # Without the names of a contract (no graph-contract manifest, or a file that cannot be read) nothing is said of one.
        (self.workspace / ".nanolize/external-names.txt").unlink()
        self.assertEqual(self.run_program(guess)[0], 0)
        self.assertEqual(json.loads(design_static.settings(FOLDER, {"requests"})), {"directory": FOLDER, "owned": ["requests"]})

    def test_a_report_is_what_the_gates_give_for_each_kind_of_file(self):
        report = lambda name, content: design_static.report(self.write(name, content).replace(FOLDER, str(self.workspace / FOLDER) + "/"))
        self.assertEqual(report("test_export.py", GOOD), (True, []))
        self.assertEqual(report("test_hidden.py", PRIVATE), (False, ["private_name: names: extra._x"]))
        self.assertEqual(report("test_nothing.py", "import extra\n"), (False, ["no_assertion", "no_test_function"]))
        # A scenario file is judged as the harness leaves it: without the functions it takes out.
        passes, lines = report("scenario_export.py", SCENARIO)
        self.assertEqual((passes, len(lines)), (True, 1))
        every = SCENARIO.replace("def scenario_two():", "def scenario_two(first):")  # no function would be left
        self.assertEqual(report("scenario_none.py", every),
                         (False, ["invalid_scenario_function: scenario_two has parameters other than tmp_path, "
                                  "scenario_given has parameters other than tmp_path"]))
        # A benchmark file asserts nothing; its own form is the harness's to check, and the program says so.
        passes, lines = report("bench_export.py", "import extra\n\n\ndef bench_export():\n    extra.export(2)\n")
        self.assertEqual((passes, lines), (True, ["(the form of a performance file is not checked here: its functions, "
                                                  "their docstrings, its name)"]))
        self.assertEqual(report("count_calls.py", "import extra\n")[0], False)  # a count file is a test file
        # With the workspace named, the leaf's directory is held to as well, whatever way a path is written.
        placed = lambda path: design_static.report(path, FOLDER, frozenset(), str(self.workspace))  # noqa: E731
        self.write("test_export.py", GOOD)
        (self.workspace / "tests/test_export.py").write_text(GOOD)
        self.assertEqual(placed(str(self.workspace / FOLDER / "test_export.py")), (True, []))
        self.assertEqual(placed(str(self.workspace / "tests/test_export.py")),
                         (False, ["invalid_path: write the file directly in " + FOLDER]))
        # The settings are the leaf's directory and the project's own modules, as text.
        self.assertEqual(json.loads(design_static.settings(FOLDER, {"b", "a"})), {"directory": FOLDER, "owned": ["a", "b"]})
        self.assertEqual((design_static.SCRIPT, design_static.SETTINGS),
                         (".nanolize/check_design.py", ".nanolize/check_design.json"))
        self.assertIn("python " + design_static.SCRIPT + " followed by the paths of your files",
                      leaf_test_design._designer_prompt(60))

    def test_a_name_the_contract_lists_is_no_private_name_where_the_imports_of_the_file_show_it(self):
        # The gate knew nothing of the contract's list and refused every name that starts with an underscore,
        # while a reviewer is told that a listed name is public: a designer reached such a name only through
        # getattr with the name written out, which nobody told it, and a file that went round the name was vetoed.
        listed = {"pkg._core.load", "pkg.Writer", "pkg.Writer._file", "pkg.mod._helper"}
        body = "\n\n\ndef test_it():\n    assert %s\n"
        gate = lambda text, names=listed: design_static.static_reasons(text, frozenset(), names)  # noqa: E731
        for head, used in (
                ("from pkg._core import load", "load()"),  # a listed name of a private module
                ("import pkg._core", "pkg._core.load()"), ("import pkg._core as core", "core.load()"),
                ("from pkg.mod import _helper", "_helper()"),  # the listed name itself, and the name its import binds
                ("from pkg import mod", "mod._helper()"),  # an attribute of an imported name
                ("from pkg import Writer", "Writer._file"),  # a member the list names
                ("import pkg", "pkg.mod._helper() and pkg.Writer._file"),
                ("def helper():\n    from pkg.mod import _helper\n    return _helper", "helper()")):  # an import anywhere
            with self.subTest(head=head, used=used):
                self.assertEqual(gate(head + body % used), [])
                # Without a list (a job with no contract), and with a list that holds none of it: private, as before.
                self.assertEqual(gate(head + body % used, None)[0], "private_name")
                self.assertEqual(gate(head + body % used, {"pkg.other"})[0], "private_name")
        # Each part that starts with an underscore must be on the list, with what it lies in. A listed class does
        # not stand for its underscore members here, and a listed member of a private module not for the others.
        for head, used, named in (
                ("from pkg import mod", "mod._other()", "mod._other"),
                ("from pkg import Writer", "Writer._pool", "Writer._pool"),
                ("import pkg._core", "pkg._core._cache", "pkg._core._cache"),
                # What the text does not show to be the listed name stays private, listed or not: an attribute of an
                # instance or of what a call returns, a name that another statement binds, a relative import, and a
                # name that a class body of the file assigns.
                ("from pkg import Writer", "Writer()._file", "_file"),
                ("from pkg import Writer\nwriter = Writer()", "writer._file", "writer._file"),
                ("import pkg\ncore = pkg._core", "core._cache", "core._cache"),
                ("from pkg import mod\nmod = object()", "mod._helper()", "mod._helper"),
                # Another name that the file gives an import is the file's own name, whatever it is given to.
                ("import pkg.mod as _mod", "_mod.run()", "_mod"),
                ("from pkg.mod import _helper as _mine", "_mine()", "_mine"),
                ("import json as _json", "_json.dumps(1)", "_json"),
                ("from pkg.mod import _helper\n\n\ndef given(_helper):\n    return _helper", "given(1)", "_helper"),
                ("from .mod import _helper", "_helper()", "mod._helper, _helper"),
                ("from pkg import Writer\n\n\nclass Own(Writer):\n    _file = None", "Own()", "_file")):
            with self.subTest(head=head, used=used):
                self.assertEqual(gate(head + body % used), ["private_name", "names: " + named])
        # What the designer is told to write for a listed attribute of an object: both gates let it pass.
        reached = "from pkg import Writer" + body % 'getattr(Writer(), "_file")'
        self.assertEqual((gate(reached), leaf_test_design._contract_reasons(reached, {"pkg"}, sorted(listed))), ([], []))
        # A private module that holds a listed name passes this gate for any of its names; the one the contract
        # does not list is refused where the contract is asked, as any name outside it.
        other = "from pkg._core import other" + body % "other()"
        self.assertEqual(gate(other), [])
        self.assertEqual(leaf_test_design._contract_reasons(other, {"pkg"}, sorted(listed)),
                         ["outside_external_contract", "not in the external contract: pkg._core.other"])
        # The three texts that speak of the list give one status to an underscore member it does not name, which
        # no gate can tell from a listed one where getattr reads it: not public, an assertion on it is one about
        # internal state, and nobody is asked to test it. (Each reviewer's last sentence still said "nor a member
        # of a listed name" alone, which such a member is.)
        member = ("a listed class or module stands for its members, and for a member whose name starts with an "
                  "underscore (one of the form __name__ is not meant) only where the list names that member")
        unnamed = "a member whose name starts with an underscore and that the list does not name"
        designer = leaf_test_design._designer_prompt(60, graph=True)
        reviewer = leaf_test_design._reviewer_prompt(graph=True)
        excluding = leaf_test_design._exclusion_reviewer_prompt(graph=True)
        for told in (designer, reviewer, excluding):
            self.assertEqual(told.count(member), 1)
        self.assertIn("A member that starts with an underscore and that the list does not name is not public, whatever "
                      "form reaches it: do not test it.", designer)
        self.assertIn("is not public, and neither is " + unnamed + ".", reviewer)
        self.assertIn("so no test is asked to reach an underscore member that the list does not name.", reviewer)
        self.assertIn("is about internal state, and so is one about " + unnamed + ".", excluding)
        self.assertIn("so a test may be left out that only asserts on an underscore member the list does not name.", excluding)
        # The designer's sentence on the forms that pass says what the gate holds: an import's name under its own
        # name, and no other name the file gives it.
        self.assertIn("as that name where an import binds it under its own name (another name that starts with an "
                      "underscore is the file's own, and refused)", designer)
        self.assertNotIn("as the name such an import binds", designer)
        # Every kind of file is held to the same rule, by the harness and by the program a designer runs.
        test = {"path": FOLDER + "test_listed.py", "content": "from pkg.mod import _helper" + body % "_helper()"}
        scenario = {"path": FOLDER + "scenario_listed.py",
                    "content": "from pkg.mod import _helper\n\n\ndef scenario_helped():\n    return _helper()\n"}
        count = {"path": FOLDER + "count_listed.py", "kind": "count", "content": test["content"].replace(
            "def test_it():\n", 'def test_it():\n    """Counting the calls of one helper for one input."""\n')}
        for names, private in ((listed, []), (None, ["private_name", "names: pkg.mod._helper, _helper"])):
            self.assertEqual(leaf_test_design._proposal_reasons(test, "extra", self.workspace, set(), listed=names), private)
            self.assertEqual(leaf_test_design._scenario_reasons(scenario, "extra", self.workspace, set(), listed=names), private)
            self.assertEqual(leaf_test_design._performance_reasons(count, "extra", self.workspace, set(), listed=names), private)
        (self.workspace / ".nanolize/external-names.txt").write_text("".join(name + "\n" for name in sorted(listed)))
        (self.workspace / design_static.SETTINGS).write_text(design_static.settings(
            FOLDER, frozenset(), (), {"pkg"}, ".nanolize/external-names.txt"))
        member = "from pkg import Writer" + body % "Writer()._file"
        paths = [self.write("test_listed.py", test["content"]), self.write("scenario_listed.py", scenario["content"]),
                 self.write("test_member.py", member)]
        code, lines = self.run_program(*paths)
        self.assertEqual((code, lines[:-1]), (1, [
            paths[0] + ": passes the rules before a run", paths[1] + ": passes the rules before a run",
            paths[2] + ": REFUSED before it would run", "    " + ": ".join(gate(member))]))
        # Without the list (a file that cannot be read) the program refuses the name, as a job without a contract does.
        (self.workspace / ".nanolize/external-names.txt").unlink()
        self.assertEqual(self.run_program(paths[0])[1][:2], [paths[0] + ": REFUSED before it would run",
                                                             "    private_name: names: pkg.mod._helper, _helper"])

    def test_the_program_says_of_the_form_of_a_performance_file_what_the_harness_says(self):
        # The program said nothing of a performance file's form, so a designer learned of a bench_ function that
        # is async, of a ninth one or of a missing docstring a round later. The form its text shows is now one
        # piece of code that the harness and the program both run.
        self.assertEqual((design_static.BENCH, design_static.FILE_KINDS[2:]), (performance.PREFIXES["time"], (
            ("benchmark", performance.PREFIXES["time"] + r"[a-z0-9_]+\.py"),
            ("count", performance.PREFIXES["count"] + r"[a-z0-9_]+\.py"))))
        bounds = (performance.MAX_CASES, leaf_test_design.MAX_MEASURED_DESCRIPTION)
        self.assertEqual(json.loads(design_static.settings(FOLDER, frozenset(), measured=bounds))["performance"],
                         {"max_functions": performance.MAX_CASES, "max_description": 300})
        (self.workspace / design_static.SETTINGS).write_text(design_static.settings(FOLDER, frozenset(), measured=bounds))
        said = '    """Exporting the number 2 once."""\n'
        files = {
            "bench_good.py": ("time", "import extra\n\n\ndef bench_export():\n" + said + "    extra.export(2)\n", []),
            "bench_async.py": ("time", "import extra\n\n\nasync def bench_export():\n" + said + "    extra.export(2)\n",
                               ["invalid_benchmark_function: bench_export is async"]),
            "bench_setup.py": ("time", "import extra\n\n\nasync def setup_export():\n    return 2\n\n\n"
                               "def bench_export(data):\n" + said + "    extra.export(data)\n",
                               ["invalid_benchmark_function: bench_export has a setup_ function that is async"]),
            "bench_many.py": ("time", "import extra\n" + "".join(
                "\n\ndef bench_export_%d():\n    extra.export(%d)\n" % (number, number) for number in range(9)),
                ["too_many_benchmark_functions: 9 bench_ functions; a file holds at most 8: put the others into "
                 "another file",
                 "measured_without_description: functions without a docstring of one sentence (at most 300 characters) "
                 "that says what work is measured: bench_export_0, bench_export_1, bench_export_2, bench_export_3, "
                 "bench_export_4"]),
            "bench_none.py": ("time", "import extra\n\n\ndef test_export():\n    assert extra.export(2)\n",
                              ["test_in_benchmark_file", "no_benchmark_function"]),
            "count_twice.py": ("count", "import extra\n\n\nclass TestOne:\n    def test_calls(self):\n" + said.replace(
                '    """', '        """') + "        assert extra.export(2)\n\n\nclass TestTwo:\n    def test_calls(self):\n"
                "        assert extra.export(3)\n",
                ["repeated_test_name: test_calls",
                 "measured_without_description: functions without a docstring of one sentence (at most 300 characters) "
                 "that says what work is measured: TestTwo::test_calls"]),
            "count_inner.py": ("count", "import extra\n\n\ndef make():\n    def test_inner():\n        assert extra.export(2)\n"
                               "    return test_inner\n", ["no_test_function"])}
        elsewhere = self.workspace / "elsewhere"  # the harness also refuses a path that is taken: asked of an empty tree
        elsewhere.mkdir()
        for name, (kind, content, form) in files.items():
            with self.subTest(name=name):
                passes, lines = design_static.report(str(self.workspace / self.write(name, content)), measured=bounds)
                self.assertEqual((passes, lines), (not form, form + [design_static.PERFORMANCE_UNCHECKED]))
                harness = leaf_test_design._performance_reasons(
                    {"path": FOLDER + name, "kind": kind, "content": content}, "extra", elsewhere, set(), launch=["python"])
                self.assertEqual(harness, [part for line in form for part in line.split(": ", 1)])
        # The program as a designer runs it reads the bounds from its settings; without them (a session that is not
        # asked for performance files) it says, as before, that it does not check the form.
        async_file, good = FOLDER + "bench_async.py", FOLDER + "bench_good.py"
        code, lines = self.run_program(async_file, good)
        self.assertEqual((code, lines[:-1]), (1, [
            async_file + ": REFUSED before it would run", "    invalid_benchmark_function: bench_export is async",
            "    " + design_static.PERFORMANCE_UNCHECKED,
            good + ": passes the rules before a run", "    " + design_static.PERFORMANCE_UNCHECKED]))
        for text in ("what a docstring says", "which claim the answer names", "collect the file as a test file",
                     "whether this job takes a count file at all",
                     "how many timed functions the job still accepts"):  # what stays the harness's to check
            self.assertIn(text, design_static.PERFORMANCE_UNCHECKED)
        (self.workspace / design_static.SETTINGS).write_text(design_static.settings(FOLDER, frozenset()))
        self.assertEqual(self.run_program(async_file)[1][:2], [
            async_file + ": passes the rules before a run",
            "    (the form of a performance file is not checked here: its functions, their docstrings, its name)"])

    def test_no_scenario_case_is_named_after_a_test_of_the_original(self):
        # An author is told the name of a scenario case that failed, and never the name of a test. A case's
        # name was held to its form alone, so a designer could name a case after a test of the original.
        tests = design_static.test_names([
            "tests/test_meter.py::test_format_meter", "tests/test_meter.py::TestBar::test_load[1]",
            "tests/test_meter.py::test_meter_handles_wide_text", "tests/test_meter.py", "tests/test_meter.py::TestBar", None])
        self.assertEqual(tests, {"test_format_meter", "test_load", "test_meter_handles_wide_text"})
        carried = {name: design_static.after_test(name, tests) for name in (
            "scenario_test_load", "scenario_Test_Format_Meter_again", "scenario_format_meter",
            "scenario_meter_handles_wide_text_twice", "scenario_format_meter_of_a_wide_bar", "scenario_load",
            "scenario_latest_load", "scenario_reformat_meter")}
        self.assertEqual(carried, {
            "scenario_test_load": True,  # a test's whole name, however short
            "scenario_Test_Format_Meter_again": True,  # in any case of its letters
            "scenario_format_meter": True,  # the name without its test_, as all of the case's name
            "scenario_meter_handles_wide_text_twice": True,  # a name of three words inside a longer one
            "scenario_format_meter_of_a_wide_bar": False,  # two words inside a longer name: what the test tests
            "scenario_load": False,  # too short to be a test's name
            "scenario_latest_load": False, "scenario_reformat_meter": False})  # inside a word is not carried
        self.assertFalse(design_static.after_test("scenario_test_load", ()))  # no names known: nothing is said
        # Such a function is taken out of its file like one of the wrong form, under a code of its own.
        both = "def scenario_test_load():\n    return 1\n\n\ndef scenario_shown():\n    return 2\n"
        kept = design_static.usable_scenarios({"path": FOLDER + "scenario_named.py", "content": both}, tests)
        self.assertEqual(kept["cut"], [{"function": "scenario_test_load", "reason": "scenario_named_after_test"}])
        self.assertNotIn("scenario_test_load", kept["content"])
        self.assertNotIn("cut", design_static.usable_scenarios({"path": FOLDER + "scenario_named.py", "content": both}))
        # A file with no other function is refused, with the name and what to do.
        alone = "def scenario_test_load():\n    return 1\n"
        reasons = design_static.scenario_reasons(alone, frozenset(), tests)
        self.assertEqual(reasons, ["scenario_named_after_test", "scenario_test_load: each carries the name of a test of "
                                   "the original: name a case for the behavior it shows, not after a test"])
        self.assertEqual(design_static.scenario_reasons(alone), [])
        # The program in a designer's workspace says the same, from the names its settings hold.
        told = json.loads(design_static.settings(FOLDER, frozenset(), tests))
        self.assertEqual(told["tests"], ["test_format_meter", "test_load", "test_meter_handles_wide_text"])
        (self.workspace / FOLDER / "scenario_named.py").write_text(both)
        (self.workspace / design_static.SCRIPT).write_text(design_static.script())
        (self.workspace / design_static.SETTINGS).write_text(design_static.settings(FOLDER, frozenset(), tests))
        done = subprocess.run([sys.executable, design_static.SCRIPT, FOLDER + "scenario_named.py"], cwd=self.workspace,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("goes on without scenario_test_load, which carries the name of a test of the original", done.stdout)



class ClockDependenceTests(unittest.TestCase):
    """The original tests that depend on a clock or a helper inside the project, found by reading."""

    def marks(self, *names, source=CLOCKS, external=("pkg.Bar._stated_clock", "pkg.Limiter", "pkg.make", "pkg.retry"),
              project=frozenset({"pkg"}), classes=("pkg.Limiter",), library=("pkg.core.dt", "pkg.log.time_mod")):
        """The marks of the tests ``names`` of ``source``. The contract lists a private name of a class, a
        class, and two functions, one of which has the name of a module of the project (pkg/retry.py). Two
        modules of the project hold the library's clock by another name (import datetime as dt)."""
        found = design_static.clock_dependence(source, ["tests/test_bar.py::" + name for name in names], external, project,
                                               classes, library)
        return {test.partition("::")[2]: value for test, value in found.items()}

    def test_a_test_that_makes_time_pass_inside_the_project_is_marked_with_the_names_it_does_it_by(self):
        # Before: nothing read an original test before a designer was given it. One that advanced a simulated
        # clock through a private attribute was rewritten with real waits, which every run of the file repeats.
        every = ["test_through_a_helper", "test_reads_a_private_clock", "test_calls_a_private_sleep",
                 "test_through_a_fixture", "test_gives_a_private_name_a_time_source",
                 "test_gives_a_public_name_a_time_source", "test_replaces_the_modules_clock",
                 "test_puts_a_helper_inside", "test_a_class_of_the_project",
                 "TestMethods::test_set_up", "TestMethods::test_helper", "test_assigns_the_modules_clock",
                 "test_replaces_the_modules_datetime", "test_gives_a_stand_in_through_a_variable",
                 "test_an_object_that_a_factory_made", "test_a_module_named_like_a_listed_function"]
        self.assertEqual(self.marks(*every), {
            # Through a helper of the file: the private attributes it assigns, and the simulated clock it is given.
            "test_through_a_helper": {"internal_clock": ["bar._time", "bar._sleep", "Timer"]},
            "test_reads_a_private_clock": {"internal_clock": ["hidden(Bar())._impl._clock"]},
            "test_calls_a_private_sleep": {"internal_clock": ["Bar()._sleep"]},
            # Through a fixture of the file: an entry of a private attribute that is named for time, and a
            # class of the file that is put there in the place of something else.
            "test_through_a_fixture": {"internal_clock": ["Monitor._test['time']"], "internal_helper": ["FakeEvent"]},
            # A time source, and a time itself: the project's private state of time, which a rewrite does
            # not have (a private name is marked whatever of time it is given; a public one is not).
            "test_gives_a_private_name_a_time_source": {"internal_clock": ["bar._hook", "bar._last_time"]},
            "test_gives_a_public_name_a_time_source": {"internal_clock": ["bar.wait", "bar.sleep", "bar.source", "Timer"]},
            "test_replaces_the_modules_clock": {"internal_clock": [
                "pkg.core.time", "pkg.core._sleep", "Bar._timer", "pkg.core.perf_counter", "Bar._now", "pkg.core.sleep"]},
            "test_puts_a_helper_inside": {"internal_helper": ["Stream", "FakeEvent"]},
            # A class of the file that derives from one of the project's: what it sets on itself is the project's.
            "test_a_class_of_the_project": {"internal_clock": ["self._time"]},
            # What runs before every test of the class, and a method the test calls on itself.
            "TestMethods::test_set_up": {"internal_clock": ["self.bar._timer"]},
            "TestMethods::test_helper": {"internal_clock": ["self.bar._timer", "self.bar._clock"]},
            # Before: a plain assignment was a mark only for a value that was itself named for time, so the
            # clock of a module that a test assigns a function of its own, a mock or a dummy to went unmarked
            # where the same replacement through monkeypatch.setattr was marked; and datetime was no clock.
            "test_assigns_the_modules_clock": {"internal_clock": ["core.time", "pkg.core.sleep", "core.now", "core.datetime"]},
            "test_replaces_the_modules_datetime": {"internal_clock": ["pkg.core.datetime"]},
            # A name of a module that is named for time is the module's clock: whatever is put there is a
            # stand-in unless the file shows it to be a value. A mock or a method of a simulated clock through
            # a variable, a variable that is first bound to None, what an argument or a table of the file gives.
            # (After the first review's fixes the variable bound to None was a value, with whatever else it held.)
            "test_gives_a_stand_in_through_a_variable": {"internal_clock": [
                "core.time", "core.now", "core.sleep", "pkg.core.clock", "Timer"]},
            # Before (the fixes of the first review): an object made by a capitalized callable of any module
            # that is not the project's was the test's own, with its private names. Only one of a class of
            # the standard library is: what a factory of the tests' helpers or a plug-in made is not.
            "test_an_object_that_a_factory_made": {"internal_clock": ["bar._time", "plug._clock", "bar._sleep"]},
            # Before (the same fixes): a name counted as covered where the name before its last was the last
            # part of any listed name, or any listed name was a prefix of it. A listed function has no
            # members: pkg.retry.time is the clock of the module pkg/retry.py.
            "test_a_module_named_like_a_listed_function": {"internal_clock": [
                "pkg.retry.now", "pkg.retry.time", "retry_module.sleep", "pkg.retry.sleep"]}})
        # A parameter in brackets is not read, and a test the file does not hold has no mark.
        self.assertEqual(self.marks("test_calls_a_private_sleep[1-a]", "test_absent", "Absent::test_helper", "TestMethods"),
                         {"test_calls_a_private_sleep[1-a]": {"internal_clock": ["Bar()._sleep"]}})
        # At most MAX_MARKED names, each at most MAX_NAME characters.
        many = "from pkg import Bar\n\n\ndef test_many():\n    bar = Bar()\n" + "".join(
            "    bar._clock_%d = 0\n" % number for number in range(12)) + "    bar.%s._time = 0\n" % ".".join(["deep"] * 60)
        found = self.marks("test_many", source=many)["test_many"]["internal_clock"]
        self.assertEqual((found[:8], len(found)), (["bar._clock_%d" % number for number in range(8)], 8))
        long = self.marks("test_long", source="from pkg import Bar\n\n\ndef test_long():\n    Bar().%s._time = 0\n"
                          % ".".join(["deep"] * 60))["test_long"]["internal_clock"]
        self.assertEqual(long, ["_time"])

    def test_a_test_that_only_waits_or_keeps_to_public_names_or_to_its_own_state_is_not_marked(self):
        # A real sleep and a read of the clock; a clock of the test's own that is passed as an argument; an
        # option that is set and private names that are no clock (a timeout, a count, a timestamp, a lock, a
        # format of time, an interval, what only begins with a word for time);
        # the test's own state, also where it is named for time; what the contract states.
        plain = ["test_sleeps_for_real", "test_public_names_only", "test_sets_options", "test_own_state", "test_stated"]
        self.assertEqual(self.marks(*plain), {})
        # Before, each of these was marked. A public attribute of a class the contract lists stands with its
        # class, as where a designed file is judged, also where the file imports the class from another
        # module of the project, and so does what a call of a listed function returned: a designed test may
        # assign it. By an assignment, by a call, and by the dotted string a call is given.
        self.assertEqual(self.marks("test_a_listed_class"), {})
        self.assertEqual(self.marks("test_a_listed_class", external=(), classes=()), {"test_a_listed_class": {
            "internal_clock": ["limiter.clock", "limiter.sleep", "second.clock", "job.sleep", "limiter.now",
                               "pkg.Limiter.now", "Limiter.now"]}})
        # The name is listed and not as a class: what a call of it returned is still reached through the
        # contract, and it has no members of its own.
        self.assertEqual(self.marks("test_a_listed_class", classes=()), {"test_a_listed_class": {
            "internal_clock": ["pkg.Limiter.now", "Limiter.now"]}})
        # A clock that is handed in through the public interface: on an options object or a mock the test
        # makes of a class of the standard library, on an argument, also by a call. None is shown to be the
        # project's.
        self.assertEqual(self.marks("test_hands_a_clock_in"), {})
        # The standard library's clock is no clock inside the project: replaced by an assignment, by a call,
        # by a string, a private name of it included, and through the name a module of the project imported it
        # by (pkg.core.time is the library's time), it is no internal clock.
        # (Before, the call was marked as one, and after the first review's fixes the assignment too.)
        # So is what any module of the library that gives time or waiting holds, reached the same way.
        # (Before: only time and datetime; asyncio.sleep, threading.Timer and timeit's timer were marked
        # under a module of the project, and unmarked under their own names.)
        # It is a mark of its own: a designed file cannot replace the library's clock either (the gate
        # refuses setattr, patch and unittest.mock, and an assignment would pin which clock the rewrite calls).
        # (Before, nothing was marked, since "a rewritten test may replace it as the original does".)
        library = ["time.sleep", "threading._sleep", "pkg.core.time.sleep", "time.perf_counter", "core.time.monotonic",
                   "pkg.net.asyncio.sleep", "time.monotonic", "pkg.worker.threading.Timer"]
        self.assertEqual(self.marks("test_replaces_the_clock_of_the_library"),
                         {"test_replaces_the_clock_of_the_library": {"library_clock": library}})
        self.assertEqual(len(library), design_static.MAX_MARKED)  # as many as a mark lists; the test replaces more
        # A module of the project that holds the library's clock by another name: only the project's
        # source shows that, and the scan is told (leaf_test_design._library_clocks). Untold, it is a name
        # of the project's.
        self.assertEqual(self.marks("test_replaces_the_clock_of_the_library", library=()),
                         {"test_replaces_the_clock_of_the_library": {"internal_clock": [
                             "pkg.core.dt.datetime", "pkg.log.time_mod.time"], "library_clock": library}})
        # A module of that name that the contract lists a name of is the project's own.
        self.assertEqual(self.marks("test_replaces_the_clock_of_the_library", external=("pkg.core.time.now",)),
                         {"test_replaces_the_clock_of_the_library": {"internal_clock": [
                             "pkg.core.time.sleep", "core.time.monotonic"], "library_clock": [
                                 "time.sleep", "threading._sleep", "time.perf_counter", "pkg.net.asyncio.sleep",
                                 "time.monotonic", "pkg.worker.threading.Timer", "pkg.core.timeit.default_timer",
                                 "pkg.core.sched.time"]}})
        # Reading the library's clock, or giving a name of it a value, replaces nothing.
        plain = ("import time\nimport threading\n\n\ndef test_reads(monkeypatch):\n    assert threading._sleep\n"
                 "    time.sleep(0.01)\n    monkeypatch.setattr(time, 'timezone', 0)\n    monkeypatch.setattr(time, 'time', 5)\n")
        self.assertEqual(self.marks("test_reads", source=plain), {})
        # A time that is kept and a flag: a private name whose last word is time; a public name of an
        # instance or a class that is given anything the file does not show to stand in for a clock: what
        # is written out, computed or read from a clock, what a call returns that makes no stand-in (a
        # date, a conversion, a parsed text, the library's Timer, a function of the file), a parameter, a
        # loop variable, a name bound with another or with an annotation, a constant of the file, a time
        # of another object, by an assignment or by a call; and a module's name that is given what the
        # file shows to be a value. And a library's own word of the form _x_, and names that only end in
        # the word (read_at_run_time, out_of_time).
        # (After the first review's fixes every one of the instance's but the first four was a mark.)
        self.assertEqual(self.marks("test_keeps_times"), {})
        # The same assignment of a variable that holds a function is a mark for the module's name, where
        # anything that stands in is one; an instance's name is marked for a time source by its own name
        # or kind, or a function written in place, as before the first review.
        self.assertEqual(self.marks("test_keeps_times", source=CLOCKS.replace("pause = 0.2", "pause = frozen")),
                         {"test_keeps_times": {"internal_clock": ["core.sleep"]}})
        # The test's own state where a call puts something in its place: an instance of a class the test
        # function defines itself, and the class.
        self.assertEqual(self.marks("test_a_class_of_its_own"), {})
        # Without the contract's word for it, the stated attribute is a private one that is named for time.
        self.assertEqual(self.marks("test_stated", external=()), {"test_stated": {"internal_clock": ["Bar()._stated_clock"]}})
        # A private name that a class of the test's own binds on itself may be the test's own on anything:
        # with a helper class that keeps a _time of its own, bar._time is no longer taken for the project's.
        shadowed = CLOCKS.replace("self._now", "self._time")
        self.assertEqual(self.marks("test_through_a_helper", source=shadowed),
                         {"test_through_a_helper": {"internal_clock": ["bar._sleep", "Timer"]}})
        # Where the project's modules are not known, no class of the file is taken for one of the project's,
        # and no module for another's: its own attributes are the test's own state.
        self.assertEqual(self.marks("test_a_class_of_the_project", "test_sets_options", project=None),
                         {"test_sets_options": {"internal_clock": ["threading._sleep"]}})
        # Text that does not parse, or that is no test file, says nothing.
        self.assertEqual((self.marks("test_a", source="def test_a(:\n"), self.marks("test_a", source="")), ({}, {}))
        self.assertEqual(design_static.clock_dependence(CLOCKS, [], ()), {})

    def test_what_stands_for_time_is_a_word_of_the_name(self):
        named = [name for name in ("_time", "_sleep", "_sleepFn", "DiscreteTimer", "fakeClock", "_perf_counter", "_now",
                                   "TIME", "__time", "monotonic", "_time_fn", "time_ns", "_clock_2", "fake_sleep",
                                   "_timer", "_refresh_timer", "get_time", "time_sleep", "utc_now", "frozenTime",
                                   # A time that is kept, or a flag: the last word is time, and the words before it
                                   # say which time, not that it is the clock. (Before, the last word alone decided.)
                                   "_lastTime", "_start_time", "_last_time", "_first_time", "_end_time", "_one_time",
                                   "_build_time", "_cpu_time", "_real_time", "read_at_run_time", "out_of_time",
                                   "_sleep_time",
                                   # What only speaks of time, or only holds a word for it, is no clock.
                                   "_time_format", "_time_series", "_sleep_interval", "_now_playing", "tick",
                                   "last_tick", "_ticks", "_timeout", "_times", "timestamp", "runtime", "sometimes",
                                   "_t", "nowhere", "clockwise", "datetime", "fn", "_2", "")
                 if design_static.stands_for_time(name)]
        self.assertEqual(named, ["_time", "_sleep", "_sleepFn", "DiscreteTimer", "fakeClock", "_perf_counter", "_now",
                                 "TIME", "__time", "monotonic", "_time_fn", "time_ns", "_clock_2", "fake_sleep",
                                 "_timer", "_refresh_timer", "get_time", "time_sleep", "utc_now", "frozenTime"])
        # Of these, what a clock is read by may be a time that is kept; a sleep and a device never are.
        self.assertEqual([name for name in named if design_static.may_be_kept(name)],
                         ["_time", "_now", "TIME", "__time", "monotonic", "_time_fn", "time_ns", "get_time", "utc_now",
                          "frozenTime"])
        # A private name starts with an underscore and ends with none: a dunder and a library's _x_ are none.
        self.assertEqual([name for name in ("_time", "__time", "_target_", "__init__", "_", "__", "time")
                          if design_static._private(name)], ["_time", "__time"])

    def test_a_long_chain_of_variables_or_operators_is_read_without_recursion(self):
        # Before (the second review's fixes): a variable bound to a variable was followed by a call for each,
        # and so was each operator of a nested expression: 400 variables or 1,200 signs ended the scan of
        # the file with a RecursionError (which marks nothing for it).
        head = "from pkg import Bar, core\n\n\ndef test_deep():\n"
        signs = head + "    core.time = " + "-" * 1200 + "5\n"
        self.assertEqual(self.marks("test_deep", source=signs), {})
        # A value behind few variables is a value; behind more than MAX_FOLLOWED it is not followed, and
        # what a module's clock is given is then not shown to be one.
        for count, found in ((design_static.MAX_FOLLOWED, {}), (400, {"test_deep": {"internal_clock": ["core.time"]}})):
            chain = head + "".join("    x%d = x%d\n" % (number, number + 1) for number in range(count - 1)) \
                + "    x%d = 5\n    core.time = x0\n" % (count - 1)
            self.assertEqual(self.marks("test_deep", source=chain), found, count)
        # The same for a stand-in behind a chain, on an instance by a call: followed so far and no further.
        for count, found in ((design_static.MAX_FOLLOWED, {"test_deep": {"internal_clock": ["bar.sleep"]}}), (400, {})):
            chain = head + "    bar = Bar()\n" + "".join(
                "    x%d = x%d\n" % (number, number + 1) for number in range(count - 1)) \
                + "    x%d = lambda: 5\n    setattr(bar, 'sleep', x0)\n" % (count - 1)
            self.assertEqual(self.marks("test_deep", source=chain), found, count)

    def test_a_long_chain_of_classes_is_followed_without_recursion(self):
        # Before: the classes a class of the file derives from were followed by recursion, and a file of
        # 1,100 classes that each derive from the one before ended the scan with a RecursionError.
        for first, found in (("Bar", {"test_last": {"internal_clock": ["last._sleep"]}}), ("object", {})):
            chain = "from pkg import Bar\n\n\nclass Test0(%s):\n    pass\n" % first + "".join(
                "\n\nclass Test%d(Test%d):\n    pass\n" % (number, number - 1) for number in range(1, 1500))
            test = "\n\ndef test_last():\n    last = Test1499()\n    last._sleep(1)\n"
            self.assertEqual(self.marks("test_last", source=chain + test), found)
        # Classes that derive from each other say nothing of the project, and end.
        ring = "class One(Two):\n    pass\n\n\nclass Two(One):\n    pass\n\n\ndef test_ring():\n    one = One()\n    one._sleep(1)\n"
        self.assertEqual(self.marks("test_ring", source=ring), {})


    def test_a_fixture_of_a_conftest_and_a_helper_the_file_imports_are_followed_into_their_own_files(self):
        # Before: "Another file is not read: a fixture of a conftest.py, a helper that is imported." A test whose
        # simulated clock is put inside the project by a conftest fixture, or by a helper of the tests, was
        # given out without a mark.
        helpers = ("from pkg import core\n\n\nclass DiscreteTimer:\n    def time(self):\n        return 0.0\n\n"
                   "    def sleep(self, seconds):\n        pass\n\n\n"
                   "def attach(bar, timer):\n    bar._time = timer.time\n\n\ndef plain(bar):\n    return bar.total\n")
        conftest = ("import time\n\nimport pytest\n\nfrom .helpers import DiscreteTimer\nfrom pkg import core\n\n\n"
                    "@pytest.fixture\ndef fake_clock(monkeypatch):\n    timer = DiscreteTimer()\n"
                    "    monkeypatch.setattr(core, 'time', timer.time)\n    return timer\n\n\n"
                    "@pytest.fixture\ndef settings():\n    return {'rate': 2}\n")
        source = ("from pkg import Bar\nfrom . import helpers\nfrom .helpers import DiscreteTimer, attach\n\n\n"
                  "def test_by_a_helper():\n    bar = Bar()\n    attach(bar, DiscreteTimer())\n\n\n"
                  "def test_by_a_module():\n    bar = Bar()\n    helpers.attach(bar, None)\n\n\n"
                  "def test_by_a_fixture(fake_clock):\n    assert Bar().run()\n\n\n"
                  "def test_a_class_of_a_helper():\n    bar = Bar()\n    bar._timer = DiscreteTimer()\n\n\n"
                  "def test_plain(settings):\n    assert helpers.plain(Bar()) == 0\n")
        names = ("test_by_a_helper", "test_by_a_module", "test_by_a_fixture", "test_a_class_of_a_helper", "test_plain")
        beside = {"helpers": {".helpers": helpers}, "conftests": [(conftest, {".helpers": helpers})]}
        marks = lambda beside: {test.rpartition("::")[2]: found for test, found in design_static.clock_dependence(
            source, ["tests/test_bar.py::" + name for name in names], (), frozenset({"pkg"}), (), (), beside).items()}
        self.assertEqual(marks(beside), {
            # What a function of another file shows is a mark of its own (review D-3): the test took the
            # fixture or called the helper, which does not show that what it asserts depends on a clock.
            "test_by_a_helper": {"shared_clock": ["bar._time"]},
            "test_by_a_module": {"shared_clock": ["bar._time"]},
            # The fixture is read with the imports of its own file: core is the project's there.
            "test_by_a_fixture": {"shared_clock": ["core.time", "DiscreteTimer"]},
            # A class the file takes from a helper counts as a class of the file: here a simulated clock,
            # which the test's own body puts inside the project.
            "test_a_class_of_a_helper": {"internal_clock": ["bar._timer", "DiscreteTimer"]}})
        # Review D-3: a fixture most tests of a directory take puts a simulated timer in the application, and a
        # test that takes it asserts nothing about time. It was marked as a test with an internal clock of its
        # own, which its designer may call unverifiable and the owner's setting settles unread.
        shared = ("import pytest\n\nfrom pkg import core\n\n\nclass FakeTimer:\n    def time(self):\n        return 0.0\n\n"
                  "    def sleep(self, seconds):\n        pass\n\n\n@pytest.fixture\ndef app():\n"
                  "    core._timer = FakeTimer()\n    return core\n")
        doubles = "def test_doubles(app):\n    assert app.run(2) == 4\n"
        self.assertEqual(design_static.clock_dependence(
            doubles, ["tests/test_old.py::test_doubles"], (), frozenset({"pkg"}), (), (), {"conftests": [(shared, {})]}),
            {"tests/test_old.py::test_doubles": {"shared_clock": ["core._timer", "FakeTimer"]}})
        # Without what lies beside the file nothing of another file is read, as before there was any of it:
        # only what the file itself shows.
        self.assertEqual(marks(None), {"test_a_class_of_a_helper": {"internal_clock": ["bar._timer"]}})
        # A file beside it that does not parse is no file.
        self.assertEqual(marks({"helpers": {".helpers": "def (:\n"}, "conftests": [("def (:\n", {})]}),
                         {"test_a_class_of_a_helper": {"internal_clock": ["bar._timer"]}})

    def test_what_a_fixture_every_test_of_a_directory_gets_does_is_a_mark_of_its_own(self):
        # An autouse fixture of a conftest.py marks every test below it, whether or not the test depends on it.
        # So it is neither an internal clock nor a library clock of the test, the marks a reviewer is told
        # more about: said of a whole directory, that would waive two of its rules for every test there.
        conftest = ("import time\n\nimport pytest\n\n\n@pytest.fixture(autouse=True)\ndef no_sleep(monkeypatch):\n"
                    "    monkeypatch.setattr(time, 'sleep', lambda seconds: None)\n")
        outer = ("import pytest\n\nfrom pkg import core\n\n\n@pytest.fixture(autouse=True)\ndef frozen(monkeypatch):\n"
                 "    monkeypatch.setattr(core, 'time', lambda: 5)\n")
        source = ("import time\n\nfrom pkg import Bar\n\n\ndef test_plain():\n    assert Bar().run()\n\n\n"
                  "def test_replaces(monkeypatch):\n    monkeypatch.setattr(time, 'sleep', lambda seconds: None)\n")
        found = design_static.clock_dependence(
            source, ["tests/unit/test_bar.py::test_plain", "tests/unit/test_bar.py::test_replaces"], (), frozenset({"pkg"}),
            (), (), {"conftests": [(conftest, {}), (outer, {})]})
        # Review D-12: a fixture that a test asks for by name without taking it (usefixtures, on the function or
        # on its class) is its own choice, like an argument, and was not followed.
        named = ("import time\n\nimport pytest\n\n\n@pytest.fixture\ndef no_sleep(monkeypatch):\n"
                 "    monkeypatch.setattr(time, 'sleep', lambda seconds: None)\n")
        asking = ("import pytest\n\nfrom pkg import retry\n\n\n@pytest.mark.usefixtures('no_sleep')\ndef test_retries():\n"
                  "    assert retry(3)\n\n\n@pytest.mark.usefixtures('no_sleep')\nclass TestRetry:\n"
                  "    def test_twice(self):\n        assert retry(2)\n\n\ndef test_plain():\n    assert retry(1)\n")
        self.assertEqual(design_static.clock_dependence(
            asking, ["t.py::test_retries", "t.py::TestRetry::test_twice", "t.py::test_plain"], (), frozenset({"pkg"}),
            (), (), {"conftests": [(named, {})]}),
            {"t.py::test_retries": {"shared_clock": ["time.sleep"]}, "t.py::TestRetry::test_twice": {"shared_clock": ["time.sleep"]}})
        self.assertEqual(found, {
            # In the order of the marks: what is a clock inside the project, then what is the library's.
            "tests/unit/test_bar.py::test_plain": {"autouse_clock": ["core.time", "time.sleep"]},
            # What the test itself does is its own mark, and is not said a second time.
            "tests/unit/test_bar.py::test_replaces": {"library_clock": ["time.sleep"], "autouse_clock": ["core.time"]}})


if __name__ == "__main__":
    unittest.main()
