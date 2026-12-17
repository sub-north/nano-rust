# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The benchmark generator of each language, one row a generator.

A job with performance acceptance on designs benchmark files for a selected leaf with the generator of
the leaf's own language (languages.generator(language, "benchmark")): "native" (Python: the code main
has, which stays where it is in leaf_test_design and performance), "compiled" (C/C++, Rust, Go: the
toolkit nanolize.compiled) and "node" (ES modules). What differs between generators is here, and here
alone: ``of`` is the one place that asks the table of languages which generator a language has, and
the design (leaf_test_design), the job's step (execution) and the kernel (performance) call the
functions of the row it returns. A row is a Generator; the native row has the flags and nothing else,
since its callers run main's code for it unchanged.

What a row says, by who asks:

The job's step and the design, of a leaf (``language``: the leaf's; ``record``: what the design knows
of a leaf of that generator, for a compiled leaf leaf_test_design.compiled_designs' entry
{"language", "shell", "test", "scenario"}):

- ``needs_command``: whether its benchmark files are started through the job's one command for a
  designed test file (the native generator's and Node's are, unless a Node leaf is asked with a command
  of its own; the compiled one builds and runs with its toolkit and needs none), so that a job without
  that command is refused only where a target needs it.
  That the command starts a Python interpreter is asked of the native row's targets alone;
- ``count_files``: whether a session may also write count files (scope "leaves");
- ``file_name(language, record)``: how a benchmark file is named, as a designer is told
  (``bench_<name>.cpp``); ``is_file(path, leaf, language, record, place)``: whether ``path`` is such a file's,
  directly in the leaf's directory (``place``: where the leaf's designed files stand, for a leaf whose test
  runner collects no file under the designed tests' directory: leaf_test_design.places; its benchmark file
  stands with its test files, and the test file of a run is written beside it);
- ``gate(test, leaf, tree, taken, record, place)``: (reasons, whether they end the gate): why a proposed benchmark file
  is refused for its path and for what its text holds, before its benchmarks are read (what holds for
  the benchmarks of every generator is leaf_test_design._performance_reasons'); ``benchmarks(test)``:
  what the file measures, [(name, sentence, what is wrong with its form or None, the claim it names
  itself or None)], or None for a text that cannot be read;
- ``check(template, name, leaf, path, device, record)``: the file's check;
- ``payload(language, record)``: what a session's payload holds under ``performance`` beside the
  numbers; ``designer(language, light_seconds, performance, declared, runner)`` (``runner``: the
  test runner of the design's form, for a generator whose files run under it) and ``reviewer(language)``:
  what the designer's and the reviewer's instructions hold of benchmark files (entries of the catalog
  of prompts).

The kernel, of a file (its prepared check; a row is found for it by ``for_check``) and of a batch's arms:

- ``run(check, report, options)``: the fields of the check of one run ({"argv": ...} and, where the
  generator needs it, "env"; the compiled row's names the report apart, ``_benchmark_report``, which
  the verifier puts into the built program's command). The prepared check of a file whose row is not the native one names the row
  (``_generator``) and the file's path (``_file``), which a command's words need not end in;
- ``units(tree, plan, leaf, files)``: what a trial slows of a leaf (``files``: its benchmark files of
  the round), as plain data that travels to a node:
  {"language", "slow": [...]}, where an empty ``slow`` says that nothing of the leaf can be slowed alone
  (``no_unit`` is then the reason), unless ``unasked`` is true: then what can be slowed could not be asked
  (the reason is ``trial_unavailable``);
- ``slow(tree, modules, leaf, units, third)``: makes an export the slowed arm of ``leaf`` (called
  inside the export, before its commit; ``units``: every leaf's of this row in the batch); what it
  returns is why the export does not stand, or None. ``changed(unit)``: the files the export hands it as
  parsed Python modules (none for a generator that parses nothing);
- ``original(tree, units, third)``: what the two arms of the original get at a trial beside the export
  (nothing where they are the original as exported; a generator whose slowdown changes how the unchanged
  code runs marks them at a factor of zero, so that the three arms differ by the factor alone); what it
  returns is why the export does not stand, or None, as ``slow`` does;
- ``trial_arms(trees, leaf, unit, third)``: how the arms of a trial of ``leaf`` are calibrated
  (``trees``: by name, ARMS, after the leaf's slowed export was made). None: as every measurement is,
  by one run of the original (the native row, and a compiled language that is slowed by how the compiler
  is asked to build: its two arms of the original are the original as exported). Else an object for a
  generator whose slowdown puts something into the original's arms that costs at every call (Go, Rust:
  the marks at a factor of zero; Node: the leaf's functions marked and spending nothing), so that those
  arms are not the program a comparison will run:
  ``on()`` marks the two arms of the original for the leaf (what it returns is why the leaf's file is
  not measured, or None), ``off()`` makes them the original again, ``run_times`` is how many times the
  plain run's time a run of a marked arm may take when it is calibrated, ``max_call_seconds`` what one
  marked call may take. The kernel calibrates the CONTRACT on the original as it is, then turns the
  marks on, calibrates the trial's arms by one marked run, measures, and turns them off (a tree's marks
  are one list with one factor, so they are the leaf's alone, and only while one of its files is tried);
- ``arm(tree, files)``: what every arm gets before its commit (the place of a runner's own file beside
  the benchmark files is cleared, whatever a candidate's tree holds there), or None;
- ``around(tree, check)``: a context a run of the file is made in (a runner's own file beside the
  benchmark file, written before the run and taken out after it); nothing for a row that needs none;
- ``evidence(check, result)``: whether a run of the slowed arm shows the leaf slowed at all;
- ``counts(check)``: whether a run of the file can be asked what the leaf's slowdown counted (a run whose
  options say ``counts``: ``run`` then names where the counts are kept), and ``counted(check, report)``:
  what it counted in the run that wrote ``report``, {"calls": the outermost calls into the leaf's slowed
  files, ...}, or None where nothing was kept. The kernel runs each measured workload once alone on the
  slowed arm so, and one that made no such call never enters its leaf: a fact, where a ratio is a guess;
- ``slowed_limit(check, limit, last, factor)``: what a run of the slowed arm may take;
- ``sample_seconds``: how long the timed calls of a workload take together in one run, about (the calls
  of a run are fixed by it at the calibration); ``cpus``: how many processors of its own a measurement of
  the row's files holds and confines every run to, None for none (the native row: its files run where the
  scheduler puts them);
- ``builds``: whether each arm of a file is a build of its own. Two builds of one source differ of themselves,
  so the kernel's statistic then holds the judged arm against the better of the original's two builds, as a
  built command claim is judged; ``tolerance(settings)``: the allowed difference a file is held to, the
  owner's, and never under a floor where the arms are builds;
- ``needed(check, found)``: from how much slower on the slowed arm of a trial shows that a workload measures
  its leaf, where that is more than the allowed difference (``found``: the statistic of the workload); None
  where the allowed difference decides, as it does wherever the slowed arm is the same build with the leaf's
  functions taking longer;
- ``sentences(claimed)``: the sentences a designer reads of a trial where they differ
  (performance.explained), each as the function that renders its entry of the catalog of prompts from the
  values a sentence may name, and ``sentence(reason, claimed, language)``, which is what the kernel asks:
  the one of ``sentences`` unless a row has another for a language;
  ``build_seconds(files, calibrate)``: what a node is asked for beside the runs.
"""
from __future__ import annotations

from . import languages

NATIVE, COMPILED, NODE = "native", "compiled", "node"


class Generator:
    """The native generator's row, and what every other row starts from (see the module)."""
    name = NATIVE
    needs_command = True
    count_files = True
    no_unit = "no_exclusive_python_source"
    builds = False
    cpus = None

    @property
    def sample_seconds(self):
        from . import performance
        return performance.SAMPLE_SECONDS

    @property
    def native(self):
        return self.name == NATIVE

    # The design. The native generator's callers run main's code and ask none of these.
    def file_name(self, language, record=None):
        return languages.get(language).designed_name("benchmark", "<name>")

    def is_file(self, path, leaf, language, record=None, place=None):
        raise NotImplementedError

    def gate(self, test, leaf, tree, taken, record=None, place=None):
        raise NotImplementedError

    def benchmarks(self, test):
        raise NotImplementedError

    def check(self, template, name, leaf, path, device=None, record=None):
        raise NotImplementedError

    def payload(self, language, record=None):
        return {}

    def designer(self, language, light_seconds, performance, declared=False, runner=None):
        return None

    def reviewer(self, language):
        return None

    # The kernel.
    def run(self, check, report, options):
        from . import performance
        return {"argv": performance.command(check, report, options)}

    def units(self, tree, plan, leaf, files):
        return None

    def changed(self, unit):
        return ()

    def slow(self, tree, modules, leaf, units, third):
        raise NotImplementedError

    def original(self, tree, units, third):
        return None

    def trial_arms(self, trees, leaf, unit, third):
        return None

    def arm(self, tree, files):
        return None

    def around(self, tree, check):
        import contextlib
        return contextlib.nullcontext()

    def evidence(self, check, result):
        return True

    def counts(self, check):
        return False

    def counted(self, check, report):
        return None

    def slowed_limit(self, check, limit, last, factor):
        from . import performance
        return max(limit, performance._candidate_limit(check, None if last is None else (1 + factor) * last))

    def tolerance(self, settings):
        return settings["tolerance_percent"]

    def needed(self, check, found):
        return None

    def sentences(self, claimed=False):
        return {}

    def sentence(self, reason, claimed=False, language=None):
        return self.sentences(claimed).get(reason)

    def build_seconds(self, files, calibrate):
        return 0


class Compiled(Generator):
    """C/C++, Rust and Go: a benchmark file is built against a tree by its language's toolkit
    (nanolize.compiled) with the leaf's build shell, and the built program is run. Its check is the
    toolkit's command as words, which name the language, the shell and the file; the verifier builds for
    them before an arm's first run, outside the run's time (verification's compiled checks). The leaf is
    slowed without a change to its source: the export is marked, and the toolkit builds the leaf's own
    units so (compiled.mark).

    How a toolkit slows what is marked is the toolkit's. C/C++: the leaf's own compile units are built
    without optimisation, and the two arms of the original are the original as exported. Go and Rust (a
    toolkit whose build takes a ``factor``): every function of the leaf's own files takes its time again
    that many times, through a guard at its start. The guard itself costs, the same at every factor, so
    the two arms of the original are built with the same files marked at a factor of zero and the three
    arms differ by the factor alone. A tree's marks are one list with one factor, so the original's arms
    are marked for one leaf at a time, and only while one of its files is tried (``trial_arms``): a
    marked program takes many times the plain one's time where its calls are short, and what a contract
    says of a workload (its calls, what one call takes, whether it is short enough) is said of the
    program a comparison runs, which carries no mark."""
    name = COMPILED
    needs_command = False
    count_files = False
    no_unit = "no_own_compile_unit"
    builds = True  # every arm is built by the verifier from its own tree

    @property
    def sample_seconds(self):
        from . import performance
        return performance.BUILT_SAMPLE_SECONDS

    @property
    def cpus(self):
        from . import performance
        return performance.BUILT_CPUS

    def tolerance(self, settings):
        """The owner's tolerance, and BUILT_TOLERANCE_PERCENT where that is less: a candidate of equal code is
        another build, and builds of one source differ by more than a small tolerance allows."""
        from . import performance
        return max(settings["tolerance_percent"], performance.BUILT_TOLERANCE_PERCENT)

    def needed(self, check, found):
        """For a language that is slowed by how the compiler is asked to build (C/C++): the slowed arm is a
        build of another kind, so a workload measures its leaf only where that arm is slower than the better
        build of the original by SLOWED_BUILD_PERCENT at least, and by twice the allowed difference and what
        the two builds of the original differ by where that is more. None for a language slowed by a factor:
        its three arms are one kind of build, and differ by the factor alone."""
        from . import performance
        try:
            if self.by_factor(performance._language(check)):
                return None
        except ValueError:
            return None
        return max(performance.SLOWED_BUILD_PERCENT,
                   round(2 * found["allowed_percent"] + max(0.0, found.get("builds_percent") or 0.0), 1))

    def run(self, check, report, options):
        """The check's words with the run's options, and where this run's report goes: the stored command
        keeps its report word (the toolkit takes no path of a machine there), and the verifier puts the
        path into the built program's command (verification._run_compiled)."""
        from . import performance
        fields = {"argv": performance.command(check, report, options), "_benchmark_report": str(report)}
        if options.get("counts") and self.counts(check):
            # Where the slowdown of the built program keeps what it counted: beside the run's report, outside
            # the tree, in the directory the run may write.
            from .compiled import common
            fields["env"] = {**(check.get("env") or {}), common.SLOW_COUNTS: self._counts_file(report)}
        return fields

    @staticmethod
    def _counts_file(report):
        from pathlib import Path
        return str(Path(report).with_name("slowdown-counts"))

    def counts(self, check):
        """A toolkit that slows by a statement in every function of the leaf's files (Go, Rust) counts what
        those statements decided; one that slows by how the compiler is asked to build has nothing to count."""
        from . import performance
        try:
            return self.by_factor(performance._language(check))
        except ValueError:
            return False

    def counted(self, check, report):
        from .compiled import common
        return common.slow_counts(self._counts_file(report)) if self.counts(check) else None

    def is_file(self, path, leaf, language, record=None, place=None):
        # (A compiled leaf's designed files have one place, the designed tests' directory: its toolkit builds
        # and runs them, and no test runner of the project collects them. No design finds another for it.)
        from . import leaf_test_design
        return leaf_test_design._compiled_path(path, leaf, language, "benchmark")

    def gate(self, test, leaf, tree, taken, record=None, place=None):
        """The path a benchmark file of the leaf's language may have, and what the language's toolkit
        reads in its text (check_file), in the toolkit's own sentences: no parser of nanolize reads such a
        file, and no rule of a pytest file holds for it. With them, as for a test and a scenario file
        (leaf_test_design._compiled_reasons, in its words), that the text names what is the verifier's own
        in a tree or beside it (VERIFIER_NAMES): the marks say which leaf an arm of a trial slows, so a
        workload that reads them could be slow in that arm alone and decide where it measures nothing.
        Before, only C/C++'s toolkit read the names; a Go or a Rust benchmark file that named them went
        through, while its designer and its reviewer are told that such a file is refused."""
        from pathlib import Path
        from . import compiled, leaf_test_design as design, prompts
        reasons, language = [], test["language"]
        if not self.is_file(test["path"], leaf, language) or test["path"] in taken or (Path(tree) / test["path"]).exists():
            reasons.append("invalid_or_taken_path")
        elif design._traverses_symlink(tree, test["path"]):
            reasons.append("symlinked_path")
        kit = compiled.toolkit(language)
        refused = [str(reason)[:design.MAX_NAME * 2] for reason in kit.check_file("benchmark", test["content"])]
        # Said once: a toolkit that reads the names itself (C/C++: its own VERIFIER_NAMES) has said it.
        own = [] if hasattr(kit, "VERIFIER_NAMES") else [name for name in design.VERIFIER_NAMES if name in test["content"]]
        if own:
            refused.append(prompts.render("test_designer.feedback.answer.compiled.refused_before_build.verifier_names",
                                          names=", ".join(own)))
        if refused:
            return reasons + [design.REFUSED_BEFORE_BUILD, "; ".join(refused[:design.MAX_NAMED]) + (
                " and %d more" % (len(refused) - design.MAX_NAMED) if len(refused) > design.MAX_NAMED else "")], True
        return reasons, False

    def benchmarks(self, test):
        """The benchmarks the file registers, in its order, as its toolkit reads them in the text without
        compiling it (cases). The sentence is the comment directly above the registration without its
        ``claim: <id>`` lines, which name the claim the benchmark measures (the last, where there are
        several). None where no toolkit of this installation reads the language."""
        from . import compiled, leaf_test_design as design
        try:
            cases = compiled.toolkit(test["language"]).cases("benchmark", test["content"])
        except (ValueError, AttributeError):
            return None
        found = []
        for case in cases:
            lines = str(case.get("sentence") or "").splitlines()
            claims = [line for line in lines if design.CLAIM_LINE.fullmatch(line)]
            found.append((case["name"], "\n".join(line for line in lines if not design.CLAIM_LINE.fullmatch(line)), None,
                          design.CLAIM_LINE.fullmatch(claims[-1]).group(1) if claims else None))
        return found

    def check(self, template, name, leaf, path, device=None, record=None):
        from . import performance
        return performance.benchmark_check(template, None, name, leaf, path, device, compiled=record)

    def payload(self, language, record=None):
        from . import leaf_test_design
        return {"language": language, "file": self.file_name(language, record),
                "draft_command": ["sh", leaf_test_design.COMPILED_SCRIPT, "benchmark", "<file>"]}

    def designer(self, language, light_seconds, performance, declared=False, runner=None):
        from . import leaf_test_design
        return leaf_test_design._compiled_performance(language, light_seconds, performance, declared)

    def reviewer(self, language):
        from . import prompts
        return prompts.text("test_reviewer.performance.compiled")

    def units(self, tree, plan, leaf, files):
        """{"language", "slow"} of ``leaf``: the units its toolkit can build slowed for the leaf alone, of
        the source files the leaf alone owns; [] where the toolkit names none. Where the toolkit could not
        be asked (it cannot read the tree with the build shell, which the words of a benchmark file's check
        hold with the language, or it is not there), ``slow`` is [] too and ``unasked`` says so: that is a
        trial that could not be made, not a leaf with nothing to slow."""
        import subprocess
        from . import compiled, leaf_test_validity as validity
        said = compiled.parse_command(files[0]["check"]["argv"])
        try:
            slow = compiled.toolkit(said["language"]).units(tree, said["shell"], validity.own_sources(plan).get(leaf) or [])["slow"]
        except (ValueError, OSError, RuntimeError, NotImplementedError, subprocess.SubprocessError):
            return {"language": said["language"], "slow": [], "unasked": True}
        return {"language": said["language"], "slow": sorted(slow)}

    @staticmethod
    def by_factor(language):
        """Whether the toolkit of ``language`` slows what is marked by a factor (its build takes one, and
        the marks can hold one), and not by how the compiler is asked to build it."""
        import inspect
        from . import compiled
        try:
            return ("factor" in inspect.signature(compiled.mark).parameters
                    and "factor" in inspect.signature(compiled.toolkit(language).build).parameters)
        except (ValueError, TypeError):
            return False

    def slow(self, tree, modules, leaf, units, third):
        from . import compiled
        unit = units[leaf]
        compiled.mark(tree, unit["language"], slow=unit["slow"],
                      **({"factor": third["slow"]} if self.by_factor(unit["language"]) else {}))
        return None

    def trial_arms(self, trees, leaf, unit, third):
        """What marks the two arms of the original as the slowed arm of ``leaf`` is, at a factor of zero,
        where the leaf's toolkit slows by a factor (see the class); None for any other."""
        if unit and unit["slow"] and self.by_factor(unit["language"]):
            return Marked([trees[name] for name in ("original", "original_again")], unit["language"], unit["slow"])
        return None

    def evidence(self, check, result):
        """Whether the build of a slowed arm's run built a unit of the leaf slowed (the check names them:
        ``_units``; the result's ``build`` says which it did): where it built none so, the arm is the
        original a third time, and a time measured there shows nothing."""
        from . import verification as core
        return bool(set(check.get("_units") or ()) & set((result.get(core.BUILD) or {}).get("slowed") or ()))

    def slowed_limit(self, check, limit, last, factor):
        """Built without optimisation, or with a guard in every function: no factor says how much longer
        a run takes, so it may take UNOPTIMISED_TIMES as long as the original's."""
        from . import performance, verification as core
        return max(limit, check["timeout"] if last is None
                   else min(core.MAX_CANDIDATE_TIMEOUT, performance.UNOPTIMISED_TIMES * last + 10))

    def sentences(self, claimed=False):
        from . import performance
        return {**performance._EXPLAINED_COMPILED, **(performance._EXPLAINED_COMPILED_CLAIM if claimed else {})}

    def sentence(self, reason, claimed=False, language=None):
        """A language that is slowed by a factor has sentences of its own where they speak of the slowdown."""
        from . import performance
        if language is not None and self.by_factor(language):
            own = {**performance._EXPLAINED_FACTOR, **(performance._EXPLAINED_FACTOR_CLAIM if claimed else {})}
            if reason in own:
                return own[reason]
        return self.sentences(claimed).get(reason)

    def build_seconds(self, files, calibrate):
        """BUILD_SECONDS for each build of a tree: an arm is built once for a language, whatever the number
        of its files; the two exports of the original and the judged one at a comparison, at a trial the
        two and one slowed export for each leaf.

        A trial of a language that is slowed by a factor builds more: the two arms of the original are
        marked anew for each leaf (``trial_arms``), and a tree whose marks changed is built again (Go builds
        the package again, Rust the crate), so each leaf has three builds, the original twice at a factor
        of zero and its slowed export; and the original is built once as it is, for the calibration of the
        contract. A comparison marks nothing, and is three builds for any language."""
        from . import performance
        spoken = {}
        for item in files:
            spoken.setdefault(performance._language(item["check"]), set()).add(item["capability"])
        return performance.BUILD_SECONDS * sum(
            1 + 3 * len(leaves) if calibrate and self.by_factor(language) else 2 + (len(leaves) if calibrate else 1)
            for language, leaves in spoken.items())


class Marked:
    """The marks of a trial's two arms of the original, for one leaf of a language that is slowed by a
    factor (Compiled.trial_arms; the kernel's ``marks``): on at a factor of zero while a file of the leaf
    is tried, off for the calibration of the contract and when the file is done."""

    def __init__(self, trees, language, slow):
        self.trees, self.language, self.slow = list(trees), language, list(slow)

    @property
    def run_times(self):
        from . import performance
        return performance.MARKED_RUN_TIMES

    @property
    def max_call_seconds(self):
        from . import performance
        return performance.MARKED_CALL_SECONDS

    def on(self):
        from . import compiled
        for tree in self.trees:
            compiled.mark(tree, self.language, slow=self.slow, factor=0)
        return None

    def off(self):
        from . import compiled
        for tree in self.trees:
            compiled.mark(tree, self.language)  # nothing marked: the tree is built as it is again


ROWS = {NATIVE: Generator(), COMPILED: Compiled()}


def of(language):
    """The row of the generator that writes the benchmark files of a leaf of ``language`` (a name of
    languages.py; None is Python). The native row for a language whose generator has no row here: such
    a leaf is no benchmark target (leaf_test_design.BENCHMARK_GENERATORS), and nothing of it is asked."""
    return ROWS.get(languages.generator(language or languages.PYTHON, "benchmark"), ROWS[NATIVE])


def for_check(check):
    """The row of the generator of the benchmark file whose prepared ``check`` this is. The kernel has
    the check and nothing of the plan: a row says itself on the check where it must (``_generator``, put
    there by the measurement); a compiled file's check is known by its words; any other is the native
    generator's."""
    from . import verification as core
    if isinstance(check, dict) and check.get("_generator") in ROWS:
        return ROWS[check["_generator"]]
    return ROWS[COMPILED] if core.is_compiled(check) else ROWS[NATIVE]


def for_file(item):
    """The row of the generator of a measurement's file ``item`` ({"path", "check", ...}): by its
    ``language`` where it names one, else as for_check says of its check."""
    if isinstance(item.get("language"), str):
        return of(item["language"])
    return for_check(item.get("check"))


# The row of ES modules (JavaScript, TypeScript) is written in a module of its own, which puts it into ROWS
# when it is loaded: here, after everything that module takes from this one, or before this one by its own import.
from . import es_benchmarks  # noqa: E402,F401
