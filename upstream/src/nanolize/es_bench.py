# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark files of an ES-module project: their form, the runner, and the command of one run.

A job with performance acceptance on designs benchmark files for a leaf (performance). For a Python leaf that
is ``bench_<name>.py``, timed by benchmark_runner.py inside the project's interpreter. For a leaf of JavaScript
or TypeScript it is what this module describes; the statistic, the three arms, the contract and the record are
performance.py's and know nothing of the language.

The file. ``bench_<stem>.timed.ts`` beside the leaf's designed tests, for a project whose designed tests run
under vitest; ``bench_<stem>.timed.js`` for one whose designed tests run under Jest, whose test files are
plain JavaScript for the same reason (``file_name``). It exports functions ``bench_<name>`` and, optionally,
``setup_<name>`` (``functions`` reads them and says what is wrong with a form; ``cases`` and ``check_file``
say the same in the words of a compiled toolkit): a benchmark function takes
no parameter, or one named ``data`` exactly when the file exports ``setup_<name>``, whose result is passed to
it, built before every call and outside the timed part. Either may be ``async``: what it returns is awaited,
a benchmark's inside the timed part. No test runner collects such a file by its name: not vitest's tests
(``*.test.*``, ``*.spec.*``), not ``vitest bench`` (``*.bench.*``, ``*.benchmark.*``: a file of that name without
a ``bench(...)`` call ends the project's own ``vitest bench`` with an error, in the very tree a command claim
of the project is measured in), not Jest (``collected``, DEFAULTS). Jest also collects every file below a
directory called ``__tests__``, whatever its name: designed files do not belong there.

The runner. The text of assets/es_benchmark_runner.js, nanolize's own: one call that is not timed, untimed
calls until its warm-up time is over, then the timed calls, with ``performance.now()`` and
``process.cpuUsage()`` around each; its report is benchmark_runner.py's, field by field, so performance.read
takes it. It runs inside the test runner the job's designed tests use, because that is what loads the
project's modules as the project's tests load them (TypeScript, aliases, a transform).

How the runner's text reaches the process, and how a run is started. It is no file of the project, of a
candidate or of a designer's answer, and it is not committed anywhere. For a run, the verifier writes one
test file into the tree that is measured (``place``, with the text of ``runner_text``): ``<the benchmark
file's name without its suffix>.test.ts`` (vitest) or ``.test.js`` (Jest) beside the benchmark file, in the
directory of the job's designed tests, which a candidate may not write to (rewrite's
``designed_tests_place``). That file holds the import of the test runner's ``test``, the runner's text, and
one test that calls it with the benchmark file. **That** file is a test file by its name, on purpose: the
job's command for one designed test file starts it as it starts a designed test, with the project's own
configuration and without any pattern or configuration of nanolize's (vitest takes no pattern on its
command line, and a second configuration would have to repeat the project's). It is in the tree for the
run alone: written before each run over whatever the tree holds at that path (an author cannot change
what is run, and a run cannot change the next one's), and taken out after it (``placed`` does both,
``remove`` the second), so the project's own commands, which are measured in the same exports, never
find it. Its name is none a designed test may have (a dot stands before ``.test``).

What a run is told. Two variables of the environment (``command``): NANOLIZE_BENCHMARK_REPORT, the path the
report is written to, and NANOLIZE_BENCHMARK_OPTIONS, the options as JSON (``calls`` by function, ``only``,
``max_call_seconds``, ``sample_seconds``: benchmark_runner.py's; and ``warm_seconds``, for another warm-up
than the runner's own 0.3 seconds for each function). The command is the job's command for one
designed test file with the runner's test file in the place of ``{test_file}``; the test runner's own report
of cases goes beside the benchmark report and is not read.

What a report says beyond benchmark_runner.py's: ``slowdown``, the slowed files the process loaded, each
with its factor (es_slowdown's record; ``slowdown`` reads it). A slowed arm is compared with arms that are
marked (es_slowdown.mark_tree: factor 0), and the reports say whether they were. A run whose report is
not on the disk afterwards is no run: the runner writes through Node's own module of files, whatever a
project's setup put in its place, checks that the report is there after every write, and fails the test
where it is not.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
from pathlib import Path, PurePosixPath

from . import es_modules, languages
from . import verification as core

PREFIX, SETUP = "bench_", "setup_"  # benchmark_runner.py's
REPORT = "NANOLIZE_BENCHMARK_REPORT"    # the path of the runner's report
OPTIONS = "NANOLIZE_BENCHMARK_OPTIONS"  # the runner's options, as JSON
RUNNER = Path(__file__).with_name("assets") / "es_benchmark_runner.js"
TEST_FILE = "{test_file}"  # in a command for one designed test file
TEST_NAME = "nanolize benchmark"
TIMEOUT_MILLISECONDS = 2 ** 31 - 1  # of the one test: the longest a timer of Node takes; the run's limit is the check's
MAX_COMMENT = 2000  # characters of the comment above a benchmark function that ``functions`` gives
MAX_NAME = 200  # characters of a benchmark function's name: a report with a longer one is not read (performance.read)
RUNNERS = ("vitest", "jest")
# What each test runner collects where a project's configuration says nothing else, as a pattern that a path
# with forward slashes matches whole: vitest's ``include``, the ``include`` of ``vitest bench``, Jest's
# ``testMatch``. A benchmark file's name matches none; the test file of a run matches the two for tests.
DEFAULTS = {
    "vitest": r"(?:.*/)?[^/]*\.(?:test|spec)\.[cm]?[jt]sx?",
    "vitest bench": r"(?:.*/)?[^/]*\.(?:bench|benchmark)\.[cm]?[jt]sx?",
    "jest": r"(?:.*/)?__tests__/.*\.[jt]sx?|(?:.*/)?(?:[^/]*\.)?(?:spec|test)+\.[jt]sx?",
}

# The test file of a run, by test runner. vitest: an ES module whatever the project is, read through the
# project's transform; the benchmark file is imported inside the test, so that a file that does not load is
# reported with what it threw. Jest: a file that runs as CommonJS and as an ES module (a project's Jest may
# be either): nothing is imported at its top, ``require`` is used where there is one. Under both, a setup of
# the project that replaced the clocks before every test (fake timers) is given them back first: the runner
# reads the real ones. And under both the module of files is asked for as the real one, whatever a setup of
# the project put in its place for every test file (``vi.mock("node:fs")``, ``jest.mock("fs")``, a file
# system in memory): the report is written to the disk. (The runner itself takes Node's own where the
# process hands it out, which no test runner's mock reaches.)
_VITEST = '''// @ts-nocheck
/* eslint-disable */
// Written by nanolize for one run: its benchmark runner around <<FILE>>. No file of the project.
import { test as nanolizeTest, vi as nanolizeTimers } from "vitest";
<<RUNNER>>
nanolizeTest(<<NAME>>, async () => {
  nanolizeTimers.useRealTimers();
  const nanolizeFiles = await nanolizeTimers.importActual("node:fs");
  await nanolizeBenchmark(() => import(<<SPECIFIER>>), nanolizeFiles, process.env);
}, <<TIMEOUT>>);
'''
_JEST = '''/* eslint-disable */
// Written by nanolize for one run: its benchmark runner around <<FILE>>. No file of the project.
<<RUNNER>>
(typeof test === "function" ? test : require("@jest/globals").test)(<<NAME>>, async () => {
  if (typeof jest === "object" && jest && typeof jest.useRealTimers === "function") { jest.useRealTimers(); }
  const nanolizeFiles = typeof jest === "object" && jest && typeof jest.requireActual === "function" ? jest.requireActual("fs")
    : typeof require === "function" ? require("fs") : await import("fs");
  await nanolizeBenchmark(() => (typeof require === "function" ? Promise.resolve().then(() => require(<<SPECIFIER>>))
                                                                 : import(<<SPECIFIER>>)), nanolizeFiles, process.env);
}, <<TIMEOUT>>);
'''


def _suffix(form):
    """The suffix of a designed file of ``form`` (an ecosystem's form of a designed test): ``.ts``, ``.js``."""
    return PurePosixPath(form["name"]).suffix


def form_of(template):
    """The form of a designed test (ecosystems.forms: vitest's, Jest's) whose test runner the command for
    one designed test file starts, as the job's design reads it (leaf_test_design.form_of). ValueError for a
    command that starts neither: no benchmark of an ES module runs under it."""
    from . import leaf_test_design
    form = leaf_test_design.form_of(template)
    if form is None or form["runner"] not in RUNNERS:
        raise ValueError("the command for one designed test file starts neither vitest nor Jest: a benchmark file of an "
                         "ES module is run by the test runner of the job's designed tests")
    return form


def file_name(stem, form=None):
    """The name of a benchmark file with the lower-case ``stem``: ``bench_<stem>.timed.ts`` (the table of
    languages'), or with the suffix of ``form``'s test files where a form is given (Jest: ``.js``)."""
    name = languages.get(languages.NODE).designed_name("benchmark", stem)
    return name if form is None else name[:name.rindex(".")] + _suffix(form)


def pattern(form=None):
    """The pattern of a benchmark file's own name (a regular expression, matched whole): the table's, with
    the suffix of ``form``'s test files where a form is given."""
    return re.escape(file_name("{stem}", form)).replace(re.escape("{stem}"), "[a-z0-9_]+")


def is_benchmark(path):
    """Whether ``path`` is named as a benchmark file of an ES module is, under either test runner."""
    from . import ecosystems
    name = PurePosixPath(str(path)).name
    return any(re.fullmatch(pattern(form), name) for form in (None, *ecosystems.forms(ecosystems.NODE)))


def collected(path):
    """The test runners that collect a file at ``path`` by themselves, where a project's configuration says
    nothing else (DEFAULTS): [] for a benchmark file beside designed tests. ``["jest"]`` for any file below
    a directory called ``__tests__``: a benchmark file there would fail the project's own Jest run."""
    name = PurePosixPath(str(path)).as_posix()
    return [runner for runner, pattern in DEFAULTS.items() if re.fullmatch(pattern, name)]


def runner_file(test_file, form):
    """The path of the test file a run of the benchmark file ``test_file`` is started with, beside it:
    its name without its suffix, then what a test file of ``form`` ends with (``bench_a.timed.test.ts``)."""
    path = PurePosixPath(str(test_file))
    return str(path.with_name(form["name"].replace("{stem}", path.name[:path.name.rindex(".")] if "." in path.name else path.name)))


def runner_text(test_file, form):
    """The text of that test file: the runner's own text with what the test runner of ``form`` needs around
    it, and the one test that runs the benchmark file (named by its own name, beside the test file)."""
    name = PurePosixPath(str(test_file)).name
    text = {"vitest": _VITEST, "jest": _JEST}[form["runner"]]
    for mark, value in (("TIMEOUT", str(TIMEOUT_MILLISECONDS)), ("NAME", json.dumps(TEST_NAME)),
                        ("SPECIFIER", json.dumps("./" + name)), ("FILE", name),
                        ("RUNNER", RUNNER.read_text(encoding="utf-8").rstrip("\n"))):
        text = text.replace("<<" + mark + ">>", value)  # the runner's text last: nothing in it is replaced
    return text


def _target(tree, test_file, form):
    """(the path in the tree, the path on the disk) of the test file of a run of ``test_file``. ValueError
    for a path that leads out of the tree, by its own words or through a directory that is a link."""
    name = runner_file(test_file, form)
    target = Path(tree) / name
    inside = Path(tree).resolve()
    if os.path.isabs(name) or ".." in PurePosixPath(name).parts or inside not in (target.parent.resolve(), *target.parent.resolve().parents):
        raise ValueError("the test file of a benchmark's run is written inside the tree: " + name + " leads out of it")
    return name, target


def place(tree, test_file, template):
    """Write the test file of a run of the benchmark file ``test_file`` into ``tree`` (an export that is
    about to be measured; never a worktree) and give its path in the tree. What stands at that path is
    replaced, a link or a directory too: the file is the verifier's, whatever a tree holds there. ValueError
    for a path that leads out of the tree, by its own words or through a directory that is a link.

    The file is a test file by its name and is in the tree for one run: ``remove`` takes it out again, and
    ``placed`` does both around a run."""
    form = form_of(template)
    name, target = _target(tree, test_file, form)
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        import shutil
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(runner_text(test_file, form), encoding="utf-8")
    return name


def remove(tree, test_file, template):
    """Take the test file of a run of the benchmark file ``test_file`` out of ``tree`` again (``place``), and
    say whether one was there. Nothing but that file is taken: a directory at its path is left."""
    _, target = _target(tree, test_file, form_of(template))
    if target.is_symlink() or target.is_file():
        target.unlink()
        return True
    return False


@contextlib.contextmanager
def placed(tree, test_file, template):
    """Around one run of the benchmark file ``test_file`` in ``tree``: the run's test file is written
    (``place``; its path in the tree is given) and, however the run ends, taken out again (``remove``).

        with es_bench.placed(tree, path, template):
            ... run {**check, **es_bench.command(template, path, report, options)} in tree ...
    """
    name = place(tree, test_file, template)
    try:
        yield name
    finally:
        remove(tree, test_file, template)


def slowdown(report):
    """{file: its factor} of the slowed files (es_slowdown) that the process of the run loaded, as the
    runner copied their record into ``report``: {} for a run in a tree that is not marked, for a report
    that is not read, and for one whose words on this are not what the runner writes. An arm that a slowed
    arm is compared with says its files with a factor of 0 here (es_slowdown.mark_tree)."""
    from . import performance
    try:
        if Path(report).stat().st_size > performance.MAX_REPORT_BYTES:  # as performance.read: a larger one is not read
            return {}
        found = json.loads(Path(report).read_text(encoding="utf-8")).get("slowdown")
    except (OSError, ValueError, RecursionError, AttributeError):
        return {}
    right = isinstance(found, dict) and all(
        isinstance(name, str) and isinstance(factor, (int, float)) and not isinstance(factor, bool) and factor >= 0
        for name, factor in found.items())
    return dict(found) if right else {}


def command(template, test_file, report, options):
    """One run of the benchmark file ``test_file``, as the fields of its check: {"argv", "env"}. The argv is
    the job's command for one designed test file (``template``: its ``argv`` with ``{test_file}``; a command
    that names the benchmark file itself is taken too) with the runner's test file (``place``) in that
    place, through the same test runner the designed tests use, and the test runner's own report of cases
    beside ``report``. The env is the template's with the two variables the runner reads: where it writes
    its report (``report``, a whole path) and its options (``calls`` by function, ``only``,
    ``max_call_seconds``, ``sample_seconds``, ``warm_seconds``).

        {**check, **es_bench.command(template, path, report, options)}

    ValueError for a command that starts neither vitest nor Jest, and for a report that is no whole path
    (the run's directory is the tree)."""
    form = form_of(template)
    if not os.path.isabs(str(report)):
        raise ValueError("a benchmark's report is named by its whole path: the run's directory is the tree")
    runner, cases = runner_file(test_file, form), str(report) + ".cases"
    argv = [runner if word == str(test_file) else word.replace(TEST_FILE, runner).replace(core.JUNIT_PATH, cases)
            for word in template["argv"]]
    if runner not in " ".join(argv):
        raise ValueError("the command for one designed test file names no " + TEST_FILE)
    return {"argv": argv, "env": {**(template.get("env") or {}), REPORT: str(report),
                                  OPTIONS: json.dumps(options, sort_keys=True)}}


def _parameters(module, j):
    """The parameters of the function whose first token is j: [(name, or None for a pattern; whether it
    takes the rest; whether it has a default)], or None where the list is not read."""
    j += bool(module.N(j, "async") and not module.P(j + 1, "=>"))
    if module.N(j, "function"):
        j += 1
        j += module.P(j, "*")
        j += bool(module.kind(j) == "name" and module.P(j + 1, "(", "<"))
    if module.P(j, "<"):
        j = module._angle(j)
        if j is None:
            return None
    if module.kind(j) == "name" and module.P(j + 1, "=>"):
        return [(module.word(j), False, False)]
    if not module.P(j, "(") or j not in module.close:
        return None
    found, k, last = [], j + 1, module.close[j]
    while k < last:
        rest = bool(module.P(k, "..."))
        k += rest
        if module.kind(k) == "name":
            name, k = module.word(k), k + 1
        elif module.P(k, "{", "[") and k in module.close:
            name, k = None, module.close[k] + 1
        else:
            return None
        k += module.P(k, "?")
        if module.P(k, ":"):
            k = module._type(k + 1)
            if k is None:
                return None
        default = bool(module.P(k, "="))
        if default:
            k = module._expression(k + 1)
        found.append((name, rest, default))
        if k < last:
            if not module.P(k, ","):
                return None
            k += 1
    return found


def _comment(text, start):
    """The comment that stands directly above the line of the offset ``start``, without its marks: what a
    designer wrote of the function there. None where there is none."""
    lines = text[:text.rfind("\n", 0, start) + 1].splitlines()
    found = []
    while lines and lines[-1].strip().startswith("//"):
        found.insert(0, lines.pop().strip()[2:].strip())
    if not found and lines and lines[-1].strip().endswith("*/"):
        while lines:
            line = lines.pop().strip()
            found.insert(0, line)
            if line.startswith("/*"):
                break
        else:
            return None
        found = [re.sub(r"^/\*+|\*+/$", "", line).strip().lstrip("*").strip() for line in found]
    said = "\n".join(line for line in found if line).strip()
    return said[:MAX_COMMENT] or None


def functions(text, path):
    """The benchmark functions of a benchmark file's text, in the order of the file: [(name, the comment
    above it or None, what is wrong with its form or None)]; None for a text the reader does not read to
    its end (es_modules).

    A benchmark function is a function or an arrow of the module's top level that the file exports under a
    name ``bench_<name>`` (``export function``, ``export const ... =``, a list of exports; in a CommonJS
    file ``exports.bench_<name> =`` or ``module.exports = {...}``). Its form is right when the runner can
    time it: no generator, and no parameter but an optional one named ``data``, without a default. It takes
    ``data`` exactly when the file exports ``setup_<name>``, a function without parameters. ``async`` is
    allowed for either. A ``bench_`` function that the file declares and does not export is named with
    that, and so is a ``bench_`` export that is no function the reader reads, and one whose name is longer
    than MAX_NAME characters (a report that holds such a name is not read at all)."""
    record, module = es_modules.read(text, path), es_modules._Module(text, path)
    if not record["complete"]:
        return None
    declared = {function["qualified"]: function for function in record["functions"] if "::" not in function["qualified"]}
    public = {}  # the name a function is exported under -> the name it has in the file
    for export in record["exports"]:
        if export["from"] is None and export["name"] not in ("default", "*", "="):
            public.setdefault(export["name"], export["local"] or export["name"])

    def form(function, data):
        """(whether it takes ``data``, what is wrong with it or None); data: it may take that parameter."""
        j = next((k for k in range(module.size) if module.tokens[k][2] == function["start"]), None)
        keyword = module._shape(j)[3] if j is not None and module._shape(j) else None
        if keyword is not None and module.P(keyword + 1, "*"):
            return False, "is a generator"
        named = _parameters(module, j) if j is not None else None
        plain = named is not None and not any(rest or default for _, rest, default in named)
        takes = plain and [name for name, _, _ in named] == ["data"]
        right = plain and (not named or data and takes)
        return takes, None if right else "has parameters" + (" other than data" if data else "")

    found = []
    for name, local in public.items():
        if not name.startswith(PREFIX):
            continue
        function = declared.get(local)
        if function is None or function["body"] not in ("block", "expression"):
            found.append((10 ** 12, name, None, "is no function the file itself defines"))
            continue
        takes, wrong = form(function, True)
        if len(name) > MAX_NAME:
            wrong = "has a name of more than %d characters" % MAX_NAME
        setup = declared.get(public.get(SETUP + name[len(PREFIX):]))
        if wrong is None and setup is None and SETUP + name[len(PREFIX):] in public:
            wrong = "has a setup_ export that is no function the file itself defines"
        if wrong is None and setup is not None:
            wrong = form(setup, False)[1]
            wrong = wrong and "has a setup_ function that " + wrong
        if wrong is None and takes != (setup is not None):
            wrong = ("takes data, and the file exports no setup_ function of its name" if setup is None
                     else "has a setup_ function and does not take data")
        found.append((function["start"], name, _comment(text, function["start"]), wrong))
    exported = set(public.values())
    found += [(function["start"], name, _comment(text, function["start"]), "is not exported")
              for name, function in declared.items()
              if name.startswith(PREFIX) and name not in exported and name not in public]
    return [item[1:] for item in sorted(found, key=lambda item: item[:2])]


KINDS = ("benchmark",)  # the kinds of designed file this toolkit has; a compiled toolkit has three


def _kind(kind):
    if kind not in KINDS:
        raise ValueError("an ES module's designed files of this toolkit are benchmark files: kind must be benchmark")


def cases(kind, text, path="bench.timed.ts"):
    """What a benchmark file exports to be timed, read from its text, in the form a compiled toolkit gives
    (nanolize.compiled's ``cases``): [{"name", "sentence", "line"}] in the order of the file. ``name`` is the
    name a report has (``bench_<name>``), ``line`` where the function begins (the declaration's line, or an
    arrow's), ``sentence`` the comment directly above it (its lines one below the other; it may hold ``claim:
    <id>`` lines), "" where there is none. Every ``bench_`` function is listed, whatever its form
    (``check_file`` says what is wrong with one); [] for a text the reader does not read to its end.
    ``path`` is the file's name, which says whether ``<`` may open an element (es_modules)."""
    _kind(kind)
    record = es_modules.read(text, path)
    places = {function["qualified"]: function["line"] for function in record["functions"]}
    names = {export["name"]: export["local"] or export["name"] for export in record["exports"] if export["from"] is None}
    return [{"name": name, "sentence": comment or "", "line": places.get(names.get(name, name))}
            for name, comment, wrong in functions(text, path) or () if names.get(name, name) in places]


def check_file(kind, text, path="bench.timed.ts"):
    """Why a benchmark file is refused before any run, as sentences (nanolize.compiled's ``check_file``); none
    where nothing is held against it. Held against it: a text the reader does not read to its end; no
    benchmark function; a benchmark function the runner cannot time (``functions``). What it imports and
    calls is not looked at here (design_static_es has those rules for a file of an ES module)."""
    _kind(kind)
    found = functions(text, path)
    if found is None:
        return ["It is not read to its end: a string, a template, a comment or a bracket is not closed"]
    reasons = ["%s %s" % (name, wrong) for name, _, wrong in found if wrong is not None]
    if not any(wrong is None for _, _, wrong in found):
        reasons.insert(0, "It exports no benchmark function the runner can time (export function bench_<name>() { ... }, "
                          "with setup_<name> beside it where it takes data)")
    return reasons
