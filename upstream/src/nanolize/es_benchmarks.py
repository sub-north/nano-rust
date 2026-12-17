# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The benchmark generator of ES modules (JavaScript, TypeScript): the row "node" of benchmark_generators.

A job with performance acceptance on designs benchmark files for a selected leaf with the generator of the
leaf's own language (benchmark_generators). For a leaf of JavaScript or TypeScript whose designed tests
run under vitest or Jest, that is this row: the file's form and the runner are es_bench's, the slowdown is
es_slowdown's, and what the job's design step and the measuring kernel ask of a generator is said here, in
the words of benchmark_generators' table. The command that runs a designed test file of such a leaf is the
job's one command, or the leaf's own where the one command is not the one it is asked with (a selection
that holds Python source too: leaf_test_design.es_measured).

What differs from a Python benchmark file, and why:

- The file has the name es_bench gives one (``file_name``: one for vitest's form of a designed test, one
  for Jest's, neither a name a test runner collects by itself) and lies beside the leaf's designed tests.
  It is run INSIDE the test runner of the leaf's designed tests, which is what loads the project's modules
  as its tests load them. So the file's check is the command for one designed test file of its leaf with
  the benchmark file in the place of ``{test_file}``: words alone, nothing of a machine. A run (``run``) is
  that command with the runner's own test file in the benchmark file's place and two variables of the
  environment (es_bench.command).
- The runner's test file is the verifier's, and it is in a tree for one run (``around``: es_bench.place
  and remove): written beside the measured file before each run and taken out when the run has ended. So
  code under test cannot change it for the next run, it is in no commit and in no signature of an arm,
  and a command of the project that runs in the tree never collects it. Its place is cleared in every arm
  before the arm's commit (``arm``), whatever a candidate's tree holds there.
- The leaf is slowed by marking the bodies of its own functions (es_slowdown): each spends the time of
  its outermost call again. The marking alone changes how fast a function runs, by more or by less,
  apart from the factor: a function that is called very often and does little takes many times its time
  marked. So the arm that slows a leaf is compared with the original marked for that leaf and spending
  nothing (es_slowdown.mark_tree), never with the original as it is: the three arms of a trial then
  differ by the factor of one leaf and by nothing else. But what a contract keeps of a file is the plain
  program's, which every comparison runs: how often a function is called, what one call takes, and that
  one call is not too long. So the two arms of the original are exported as the original is, the run that
  calibrates a file's contract finds them so, and they are marked for the leaf only while one of its files
  is tried (``trial_arms``: the kernel turns the marks on after that run, calibrates the trial's own calls
  and limits by one run of the marked original, measures, and turns them off: TrialMarks). When a file is
  done every arm of the original is the original again, byte for byte, which is also what the kernel holds
  an arm to when it asks whether a file's runs changed it.
- What a trial slows of a leaf (``units``) is what a knockout of it replaces: the ES modules it alone
  owns and, on a graph contract, the exports that are its own in a file it shares, at the places the
  structure index gives where the plan carries them. It is plain data, so that it reaches a compute node.
- A benchmark file takes nothing from the test runner: no test, no import of it, no call on its objects
  (``gate``). A file that replaced the clocks would be timed by clocks that stand still.
"""
from __future__ import annotations

import contextlib
import copy
import re
from pathlib import Path

from . import design_static_es, es_bench, es_knockout, es_modules, es_slowdown, languages, prompts
from .benchmark_generators import NODE, ROWS, Generator, Marked

# The packages and the objects of a test runner: a benchmark file imports and calls none of them.
RUNNER_PACKAGES = ("vitest", "@jest/globals", "jest", "node:test", "test")
RUNNER_OBJECTS = ("vi", "vitest", "jest")
MAX_NAMED = 10  # names a refusal lists
MAX_NAME = 120  # characters of one of them

# What a designer reads of a trial where the sentence differs from the one of a Python benchmark
# (performance._sentence): what is slowed of an ES module, and its own words for a failure. A row is the
# function that renders its entry of the prompt catalog (test_designer.feedback.benchmark.node.<code>, and
# .node.claim.<code> for a claim's) from the values a sentence may name (performance.explained's ``said``), as
# the rows of performance._EXPLAINED are. What was measured is said as of a Python leaf, for a leaf and for a
# claim: each of the two is one entry, which fills a slot here.
EXPLAINED = {
    "slowdown_not_detected": lambda said: prompts.render(
        "test_designer.feedback.benchmark.node.slowdown_not_detected",
        measured=prompts.render("test_designer.feedback.benchmark.slowdown_not_detected.measured",
                                times=said["times"], slowed=said["slowed"], allowed=said["allowed"])),
    "fails_on_original": lambda said: prompts.render(
        "test_designer.feedback.benchmark.node.fails_on_original", error=said["error"]),
    "no_function_bodies": lambda said: prompts.text("test_designer.feedback.benchmark.node.no_function_bodies"),
    "no_exclusive_source": lambda said: prompts.text("test_designer.feedback.benchmark.node.no_exclusive_source"),
    "not_reported": lambda said: prompts.text("test_designer.feedback.benchmark.node.not_reported"),
    "fails_when_slowed": lambda said: prompts.render(
        "test_designer.feedback.benchmark.node.fails_when_slowed", error=said["error"]),
    # A workload that is short enough as the project is, and whose call with every function of the leaf marked
    # (which the trial's two arms of the original are too) takes too long for a trial to end (a case's ``marked``).
    "too_slow_marked": lambda said: prompts.render(
        "test_designer.feedback.benchmark.node.too_slow_marked", limit=said["limit"]),
}
EXPLAINED_CLAIM = {
    "slowdown_not_detected": lambda said: prompts.render(
        "test_designer.feedback.benchmark.node.claim.slowdown_not_detected",
        measured=prompts.render("test_designer.feedback.benchmark.claim.slowdown_not_detected.measured",
                                times=said["times"], slowed=said["slowed"], allowed=said["allowed"])),
}


def record(template):
    """What a design knows of a leaf of this generator (benchmark_generators' ``record``) where its one
    command for a designed test file is ``template``: {"language", "form"}, the form of the job's designed
    tests (ecosystems.forms: vitest's, Jest's), whose test runner runs the leaf's benchmark files too. None
    for a design whose command starts neither: no benchmark of an ES module runs under it."""
    try:
        return {"language": languages.NODE, "form": es_bench.form_of(template)} if template is not None else None
    except ValueError:
        return None


def taken_from_runner(content, path):
    """What a benchmark file's text takes from a test runner: (the runner's packages it imports or
    requires and the calls on the runner's objects, as names; whether it defines a test). ([], False)
    for a text that takes nothing of one, and for one the reader does not read to its end (that has its
    own reason)."""
    read = es_modules.read(content, path)
    if not read["complete"]:
        return [], False
    calls = es_modules.calls(content, path)
    found = [item["specifier"] for item in read["imports"] if item["specifier"] in RUNNER_PACKAGES and not item["type_only"]]
    found += [call["name"].replace("()", "") for call in calls
              if len(design_static_es._parts(call["name"])) > 1 and design_static_es._parts(call["name"])[0] in RUNNER_OBJECTS]
    return list(dict.fromkeys(found)), bool(design_static_es._tests(calls))


def borrowed(content, path):
    """Why a test file of a leaf that imports from a benchmark file is refused before it runs: the code
    and the files it names; [] for one that imports none, and for a text the reader does not read to its
    end. A benchmark file is timed alone and may be refused alone: a test file that took a helper from it
    passed its trial beside it and would be published without it (leaf_test_design._borrowed says the same
    of a pytest file). A file is one of a benchmark's by its name (es_bench.is_benchmark), with or without
    the suffix an import may leave out."""
    read = es_modules.read(content, path)
    if not read["complete"]:
        return []
    found = []
    for item in read["imports"]:
        name = (item["specifier"] or "").replace("\\", "/").rsplit("/", 1)[-1]
        if name and any(es_bench.is_benchmark(name + suffix) for suffix in ("", ".ts", ".js")):
            found.append(item["specifier"])
    found = list(dict.fromkeys(found))
    return ["imports_benchmark_file", "imports: " + ", ".join(name[:MAX_NAME] for name in found[:MAX_NAMED])] if found else []


def _form(runner):
    """The form of a designed test (ecosystems.forms) whose test runner is ``runner``; the default's for None."""
    from . import ecosystems
    forms = ecosystems.forms(ecosystems.NODE)
    return next((form for form in forms if form["runner"] == runner), forms[0])


class Marks:
    """The marks of one arm of the original at a trial, for one leaf (``unit``: the row's ``units``): ``on``
    marks the leaf's modules in ``tree`` as a slowed arm has them, spending nothing (es_slowdown.mark_tree),
    ``off`` makes them the original's again, byte for byte (and does nothing to an arm that is not marked).
    A second ``on`` writes what the first one made: the modules are marked once."""

    def __init__(self, tree, unit):
        self.tree, self.unit = Path(tree), unit
        self.plain = None   # {module: its bytes as the export has them}, while the arm is marked
        self.marked = None  # {module: its bytes marked}, once they were made

    def on(self):
        self.plain = {name: (self.tree / name).read_bytes() for name in self.unit["slow"] if (self.tree / name).is_file()}
        if self.marked is None:
            Node._marked(self.tree, self.unit)
            self.marked = {name: (self.tree / name).read_bytes() for name in self.plain}
        else:
            for name, data in self.marked.items():
                (self.tree / name).write_bytes(data)

    def off(self):
        if self.plain is None:
            return
        for name, data in self.plain.items():
            (self.tree / name).write_bytes(data)
        self.plain = None


class TrialMarks(Marked):
    """The marks of a trial's two arms of the original for one leaf (Node.trial_arms; the kernel's ``marks``),
    in the shape the compiled row's have (benchmark_generators.Marked: how long a marked run and a marked
    call may take are the kernel's numbers for every generator): ``on`` marks the leaf's modules in both arms,
    spending nothing, ``off`` makes both the original again, also where ``on`` ended in the middle."""

    def __init__(self, trees, unit):
        self.arms = [Marks(tree, unit) for tree in trees]

    def on(self):
        for arm in self.arms:
            arm.on()
        return None

    def off(self):
        for arm in self.arms:
            arm.off()


class Node(Generator):
    """JavaScript and TypeScript (see the module)."""
    name = NODE
    needs_command = True   # the benchmark file runs under the test runner of the one command, or of the leaf's own
    count_files = False    # a count file is a pytest file
    no_unit = "no_exclusive_source"

    # The design.
    def file_name(self, language, record=None):
        return es_bench.file_name("<name>", (record or {}).get("form"))

    def is_file(self, path, leaf, language, record=None, place=None):
        """Whether ``path`` is a benchmark file's of ``leaf``: directly in the leaf's directory, under the
        name of the form of the job's designed tests (``record``), or under either test runner's name
        where no record says the form (a reader of a session's workspace: the gate holds the name). The
        leaf's directory is the one its test files stand in: under ``place`` where the design found one
        for the leaf, because the project's test runner collects no file under the designed tests' directory
        (leaf_test_design.places). The test file of a run is written beside the benchmark file
        (es_bench.place), so a benchmark file runs only where a test file of the leaf does. (Before, the
        directory was always the one under the designed tests' directory: the session of such a leaf is told
        its place as its directory, wrote its benchmark file there, and the file was read as none.)"""
        from . import leaf_test_design
        directory = leaf_test_design._directory(leaf, place)
        name = path[len(directory):] if isinstance(path, str) and path.startswith(directory) else ""
        if not name or "/" in name:
            return False
        form = (record or {}).get("form")
        return bool(re.fullmatch(es_bench.pattern(form), name)) if form else es_bench.is_benchmark(name)

    def gate(self, test, leaf, tree, taken, record=None, place=None):
        """The path a benchmark file of the leaf may have (``place``: is_file's), the rules a designed test file of an ES module
        obeys in what it imports, calls and names (design_static_es; a benchmark file holds no test and
        asserts nothing, so the two codes that ask for them do not apply), that it defines no test
        (``test_in_benchmark_file``) and that it takes nothing else from a test runner
        (``uses_test_runner``, with the names). Its benchmark functions are read after this
        (``benchmarks``), with every other generator's."""
        from . import leaf_test_design as design
        reasons = []
        if not self.is_file(test["path"], leaf, test.get("language"), record, place) or test["path"] in taken \
                or (Path(tree) / test["path"]).exists():
            reasons.append("invalid_or_taken_path")
        elif design._traverses_symlink(tree, test["path"]):
            reasons.append("symlinked_path")
        static = design_static_es.static_reasons(test["content"], design._own_packages(tree), test["path"])
        reasons += [item for item in static if item not in ("no_test_function", "no_assertion")]
        named, tests = taken_from_runner(test["content"], test["path"])
        if tests:
            reasons.append("test_in_benchmark_file")
        if named:
            reasons += ["uses_test_runner", prompts.render(
                "test_designer.feedback.performance.uses_test_runner",
                names=", ".join(name[:MAX_NAME] for name in named[:MAX_NAMED]))]
        return reasons, False

    def benchmarks(self, test):
        """The benchmark functions the file exports, in its order, as es_bench reads them: [(name, the
        sentence, what is wrong with its form or None, the claim it names itself or None)]; None for a
        text the reader does not read to its end. The sentence is the comment directly above the function
        without its ``claim: <id>`` lines, which name the claim the function measures (the last, where
        there are several)."""
        from . import leaf_test_design as design
        functions = es_bench.functions(test["content"], test.get("path") or es_bench.file_name("bench"))
        if functions is None:
            return None
        found = []
        for name, comment, wrong in functions:
            lines = (comment or "").splitlines()
            claims = [line for line in lines if design.CLAIM_LINE.fullmatch(line)]
            found.append((name, "\n".join(line for line in lines if not design.CLAIM_LINE.fullmatch(line)), wrong,
                          design.CLAIM_LINE.fullmatch(claims[-1]).group(1) if claims else None))
        return found

    def check(self, template, name, leaf, path, device=None, record=None):
        """The check of one benchmark file: the one command for a designed test file with its environment
        and limits, the benchmark file in the place of ``{test_file}``, compared by exit. The words are
        what a contract keeps; a run puts the runner's test file in the benchmark file's place (``run``).
        ``device`` as for a Python benchmark file (performance.benchmark_check): the devices are hidden
        from a workload of the processor, and a file of gpu claims asks for one GPU."""
        from . import performance
        check = {key: copy.deepcopy(value) for key, value in template.items()
                 if key != "argv" and (device != "gpu" or key != "gpus")}
        if device == "cpu":
            check["env"] = {**check.get("env", {}), **performance.HIDDEN_DEVICES}
        return {**check, "name": name, "argv": [word.replace(es_bench.TEST_FILE, path) for word in template["argv"]],
                "inputs": sorted({*template.get("inputs", []), path}), "compare": "exit",
                **({"gpus": 1} if device == "gpu" else {})}

    def payload(self, language, record=None):
        return {"language": languages.NODE, "file": self.file_name(language, record),
                **({"runner": record["form"]["runner"]} if record else {})}

    def designer(self, language, light_seconds, performance, declared=False, runner=None):
        """What a designer of vitest or Jest files reads of benchmark files, in a session that is asked
        for them: what they are for (the claims of the project where the job measures what it declares,
        else the leaf), what every such file is held to, then how one is written under the test runner
        of the job's designed tests (``runner``: "jest", else vitest)."""
        from . import performance as kernel, prompts
        wanted = (prompts.render("test_designer.performance.declared.node",
                                 max_benchmarks=str(performance.get("max_benchmarks", kernel.MAX_BENCHMARKS)))
                  if declared else prompts.text("test_designer.performance.node"))
        rules = prompts.render("test_designer.performance.node.rules",
                               tolerance_percent="%g" % performance["tolerance_percent"],
                               min_seconds="%g" % kernel.MIN_CALL_SECONDS, max_seconds="%g" % kernel.MAX_CALL_SECONDS,
                               max_cases=str(kernel.MAX_CASES), max_files=str(kernel.MAX_FILES),
                               light_seconds="%g" % light_seconds)
        name = es_bench.file_name("<name>", _form(runner))  # the toolkit's word for the file's name, never written here
        written = (prompts.render("test_designer.performance.jest", file=name) if runner == "jest"
                   else prompts.render("test_designer.performance.vitest", file=name))
        return wanted + "\n\n" + rules + "\n\n" + written

    def reviewer(self, language):
        from . import prompts
        return prompts.text("test_reviewer.performance.node")

    # The kernel.
    @staticmethod
    def _template(check):
        """The command for one designed test file that the prepared ``check`` of a benchmark file was made
        of: its words with ``{test_file}`` where the file (``_file``) stands."""
        return {**check, "argv": [word.replace(check["_file"], es_bench.TEST_FILE) for word in check["argv"]]}

    def run(self, check, report, options):
        """The fields of one run's check: the check's own command with the runner's test file where the
        benchmark file (the prepared check's ``_file``) stands, and the two variables the runner reads
        (es_bench.command)."""
        return es_bench.command(self._template(check), check["_file"], report, options)

    @contextlib.contextmanager
    def around(self, tree, check):
        """Around one run in ``tree``: the run's test file is there (es_bench.place), written before the run
        over whatever the tree holds at its path, and taken out after it, however the run ends
        (es_bench.remove). Where its path leads out of the tree nothing is written: the run then finds no
        test file and gives no report, which is no run that passed."""
        template = self._template(check)
        try:
            es_bench.place(Path(tree), check["_file"], template)
        except ValueError:
            yield
            return
        try:
            yield
        finally:
            es_bench.remove(Path(tree), check["_file"], template)

    def units(self, tree, plan, leaf, files):
        """{"language", "slow", "placed"?, "exports"?} of ``leaf``: the ES modules a knockout of it
        replaces functions in (leaf_test_validity.knockout_sources: the ones it alone owns and, on a graph
        contract, the ones it shares in which exports are its own, ``exports``), with the places the
        structure index gives their functions where the plan carries them (``placed``). An empty ``slow``:
        the leaf has no ES module a slowdown could change alone."""
        from . import leaf_test_validity as validity
        sources = validity.knockout_sources(plan, tree, node=True).get(leaf) or ()
        names = [name for name in sources if es_knockout.is_source(name)]
        placed, exports = getattr(sources, "placed", None) or {}, getattr(sources, "exports", None) or {}
        return {"language": languages.NODE, "slow": names,
                **({"placed": {name: [list(place) for place in placed[name]] for name in names if name in placed}}
                   if any(name in placed for name in names) else {}),
                **({"exports": {name: sorted(exports[name]) for name in names if name in exports}}
                   if any(name in exports for name in names) else {})}

    def changed(self, unit):
        """The leaf's modules: the export hands none of them over parsed (they are no Python), and
        refuses a leaf one of whose modules is a link."""
        return tuple((unit or {}).get("slow") or ())

    @staticmethod
    def _marked(tree, unit, factor=None):
        """The modules of ``unit`` in ``tree`` marked as the original has them (es_slowdown.mark_tree: every
        body marked, nothing spent again), or with ``factor`` slowed by it; how many bodies."""
        arguments = (Path(tree), unit["slow"], unit.get("placed"), None, unit.get("exports"), None, None)
        return es_slowdown.mark_tree(*arguments) if factor is None else es_slowdown.slow_tree(*arguments, factor=factor)

    def slow(self, tree, modules, leaf, units, third):
        """The export becomes the arm in which ``leaf`` is slowed: its functions spend their time again
        ``third["slow"]`` times. Nothing else of the export is touched: the batch's other leaves are in it
        as the original has them, as they are in the two arms it is compared with (``trial_arms``).
        ``no_function_bodies`` where nothing of the leaf was marked."""
        return None if self._marked(tree, units[leaf], third["slow"]) else "no_function_bodies"

    def trial_arms(self, trees, leaf, unit, third):
        """What marks the two arms of the original for ``leaf`` while one of its files is tried, as the
        slowed arm has the leaf's modules and spending nothing (TrialMarks). Nothing is marked here: the
        kernel calibrates a file's contract on the original as it is first, then turns the marks on, and
        off when the file is done. None for a leaf of which the trial was told no module."""
        if unit and unit.get("slow"):
            return TrialMarks([trees[name] for name in ("original", "original_again")], unit)
        return None

    def arm(self, tree, files):
        """The place of the runner's test file beside each measured file is the verifier's in every arm:
        whatever a tree holds there (a candidate's own file, a link, a directory) is taken out before the
        arm's commit, so that a run's file (``around``) replaces nothing of the arm and leaves the arm as
        its commit has it. A path that leads out of the tree raises ValueError: the export does not stand."""
        for item in files:
            es_bench.place(Path(tree), item["path"], item["check"])
            es_bench.remove(Path(tree), item["path"], item["check"])
        return None

    def sentences(self, claimed=False):
        return {**EXPLAINED, **(EXPLAINED_CLAIM if claimed else {})}


ROWS[NODE] = Node()  # the table's row of this generator (benchmark_generators.of)
