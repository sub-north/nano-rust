# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The lock on the entries a test designer and its reviewer both read (``shared.test_*``).

A rule that only one of the two is told is a rule the other breaks or enforces alone: a designer
writes what its reviewer vetoes, or a reviewer lets through what the designer was told not to
write. The rules both hold stand in entries both read, and this test holds the two sides of one
design to them: the designer's sessions and the reviews of its files read the same entries of
that kind, in the same words.

An entry may be read under a condition only where both sides have it as ONE fact of the job: the
ecosystem of the design's files, the test runner of their form (a Node project's vitest or Jest),
and whether the job has a graph contract; and for the files of a leaf of a compiled language, which
one design holds beside the files of its one command, that language. Everything else a
builder is told is its own side's (a designer is told that the job offers scenario files, a
reviewer that a scenario file is among the files it reads; "earlier" is a session that starts from
refused files on one side and a file that answers a veto on the other), so an entry that depends
on it reaches one side of some design and not the other. One kind of entry is the exception, and is
held to a rule of its own: what holds for a benchmark file (PAIRED) is read by the designer that is
asked for such files and by the review that holds one, which is one fact of a file, said to each side
in its own way. What a review reads is taken from the
review itself, called as the design calls it; what the design passes to both sides is read from
its source.
"""

import ast
import inspect
import itertools
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import ecosystems, languages, leaf_test_design, performance, prompts

# The one place this lock takes the entries' name from: every entry whose id starts so.
SHARED = "shared.test_"
SOURCE = Path(leaf_test_design.__file__)
# The three facts of a job that both sides are given, by the parameter of each builder that carries them.
COMMON = ("graph", "kind", "runner")
# A fourth, for the files of a leaf of a compiled language: that language. The designer's builder takes it in
# the place of the ecosystem (as ``kind``), the builder of a review under this name, beside the ecosystem and
# the runner of the design's one command, which the review of such files is given as every review of the design.
LANGUAGE = "language"
# What each side's builder is told beside them, which no shared entry may depend on but the entries on a
# benchmark file (PAIRED, below). A parameter that is added to a builder is placed here or among the ones above
# before the lock says anything of it.
# ``benchmarks``: a designer is told the language of its leaf's benchmark files where another generator than
# the native one writes them, a reviewer that a benchmark file of ES modules is among the files it reads.
DESIGNER_OWN = ("scenarios", "migration", "performance", "declared", "earlier", "revision", "benchmarks")
REVIEWER_OWN = ("scenarios", "migration", "performance", "declared", "earlier", "benchmarks")
NO_CONDITION = ("light_seconds", "owned")
# What a side is told only together with something else: a designer is asked for the benchmark files of claims
# only where it is asked for performance files, and the benchmark file a review is told of is a performance file.
DESIGNER_NEEDS = {"declared": "performance"}
REVIEWER_NEEDS = {"declared": "performance", "benchmarks": "performance"}
# The one kind of entry that both sides read under a condition of each side's own, by the start of its id: what
# holds for a benchmark file. A designer reads it where it is asked for benchmark files, a reviewer where one
# is among its files. The two are one fact of a FILE: the gate reads a performance file only from a session
# that was asked for them, so the designer of every such file has read what its reviewer reads. Such an entry
# is held to exactly that on each side, by the language of the file (mispaired, held_for), and is no difference
# between the sides of a design (one_sided).
PAIRED = SHARED + "performance."


def held_for(language=None):
    """The entries on a benchmark file that hold for one of ``language`` (None: a Python file): the limits of a
    run for every language; the comment above a workload for every other language than Python; the margin of
    a criterion for C and C++; what a slowdown leaves of a Rust crate for Rust."""
    return {PAIRED + name for name in (
        "run_limits", *(() if language is None else ("sentence",)),
        *(("cpp_margin",) if language == languages.CPP else ()), *(("rust_macros",) if language == languages.RUST else ()))}
# Every function that joins a shared entry into what a session reads: the designer's builder and the two
# reviews' (of a design's files, and of the original tests a designer left out whole).
BUILDERS = {"_designer_prompt", "_reviewer_prompt", "_exclusion_reviewer_prompt"}
LEAF, FILE = "leaf", "tests/nanolize_contracts/leaf/test_made_up.py"


def kinds():
    return [entry.name for entry in ecosystems.ECOSYSTEMS.values() if entry.designs]


def designs():
    """Every design a job can make, as (the ecosystem of its files, the test runner of their form as the
    design gives it to both sides): each runner whose files are designed, and for pytest files none."""
    return [(kind, None if kind == ecosystems.PYTHON else runner)
            for kind in kinds() for runner in leaf_test_design.designed_runners(kind)]


def compiled():
    """The compiled languages a leaf's files are designed in, each of which a design holds beside its one command's."""
    return [name for name in languages.LANGUAGES if languages.generator(name, "test") == "compiled"]


def named(kind, runner):
    return kind + (" (" + runner + ")" if runner else "")


def _recorded(taken):
    """prompts.text and prompts.render, each noting in ``taken`` the shared entries that are read."""
    def record(real):
        def read(key, /, **values):
            text = real(key, **values)
            if key.startswith(SHARED):
                taken[key] = text
            return text
        return read
    return patch.object(prompts, "text", record(prompts.text)), patch.object(prompts, "render", record(prompts.render))


def held(build):
    """The shared entries the prompt ``build()`` makes holds: {id: its text as the builder took it}.
    An entry the builder takes from the catalog and leaves out of its prompt is not held."""
    taken = {}
    text, render = _recorded(taken)
    with text, render:
        prompt = build()
    return {key: text for key, text in taken.items() if text in prompt}


def designer(kind, graph, own, runner=None):
    """What a designer's session of a design of ``kind`` files, of the form of ``runner``, reads of the
    shared entries, with a graph contract or without, for one choice of its own conditions ({name: bool})."""
    told = dict(own)
    told["performance"] = performance.normalize(True) if own["performance"] else None
    # As a design gives it: a compiled leaf's own language, and Node's for a leaf of ES modules.
    told["benchmarks"] = (kind if kind in compiled() else languages.NODE) if own["benchmarks"] else None
    return held(lambda: leaf_test_design._designer_prompt(60, graph, kind=kind, runner=runner, **told))


class _Started(RuntimeError):
    """Raised in the runner's place: the test wants the prompt a session would be started with, no session."""


def started(call):
    """The shared entries held by the prompts with which ``call`` starts reviewers ({id: its text as the
    review's builder took it}), taken where a session is run. Every session of one call reads the same."""
    taken, seen = {}, []

    def run(role, tree, prompt, *rest, **more):
        seen.append((role, prompt))
        raise _Started()

    text, render = _recorded(taken)
    with text, render, patch.object(leaf_test_design, "_run", run), tempfile.TemporaryDirectory() as directory:
        call(Path(directory))
    assert seen and {role for role, _ in seen} == {"test_reviewer"}, seen
    found = [{key: text for key, text in taken.items() if text in prompt} for _, prompt in seen]
    assert all(item == found[0] for item in found), found
    return found[0]


def reviewer(kind, graph, own, runner=None, language=None, apart=None):
    """The same for the review of that design's files, as leaf_test_design._review starts it: called
    as the design calls it, with the list of the contract's names where the job has a contract
    (``listing``, what the design passes), files of the kinds ``own`` names and the notes it names.
    ``language``: the files are those of a leaf of that compiled language in the design, and say so
    as the design's entry of such a file does. ``apart``: (the ecosystem, the runner) of the command of
    its own that the file's leaf is asked with: the file carries that ecosystem and a check made of that
    runner's command, as the design's entry of such a file does, and the review is given the list for
    the files of such a command under that ecosystem (``listings``)."""
    # The language a file names: its compiled language, or Node's for a benchmark file of ES modules. A
    # performance file that names one is a benchmark file, with what its trial found; any other counts.
    spoken = language or (languages.NODE if own.get("benchmarks") else None)
    measured = ({"performance": "time", "trial": {"cases": [{"function": "bench_work", "measures": "How long it takes.",
                                                               "criterion": True}]}} if spoken else
                {"performance": "count", "functions": [{"name": "test_count", "measures": "How often it writes."}]})
    file = {"path": FILE, "capability": LEAF,
            **({"scenario": True} if own["scenarios"] else {}),
            **({"migrates": ["tests/test_original.py::test_it"]} if own["migration"] else {}),
            **(measured if own["performance"] else {}),
            **({"claimed": [{"id": "claim-1"}]} if own["declared"] else {}),
            **({"language": spoken} if spoken else {})}
    if apart:
        forms = {form["runner"]: form for form in (ecosystems.get(apart[0]).designed_test,
                                                   *ecosystems.get(apart[0]).designed_alternatives)}
        file.update(apart=apart[0], check={"name": "contract-leaf-1", "argv": [
            word.replace("{test_file}", FILE) for word in forms[apart[1]]["argv"]]})
    notes = {FILE: {"earlier_vetoes": [{"path": FILE, "reason": "A reason."}]}} if own["earlier"] else None
    listing = {leaf_test_design.EXTERNAL_NAMES_FILE: "a.name\n"} if graph else None
    return started(lambda directory: leaf_test_design._review(
        directory, {LEAF: {"label": "A leaf"}}, [file], directory / "review", {"run_timeout": 60.0}, math.inf, 1,
        listing, None, notes, kind=kind, runner=runner,
        **({"listings": {apart[0]: {leaf_test_design.EXTERNAL_NAMES_FILE: "src/a.ts:name\n"}}} if apart and graph else {})))


def exclusions(kind, graph, runner=None):
    """The same for the review of the original tests a designer left out whole (_review_exclusions)."""
    listing = {leaf_test_design.EXTERNAL_NAMES_FILE: "a.name\n"} if graph else None
    return started(lambda directory: leaf_test_design._review_exclusions(
        directory, {LEAF: {"label": "A leaf"}}, {LEAF: {"tests/test_original.py::test_it": "It tests internal state."}},
        directory / "review-exclusions", {"run_timeout": 60.0}, math.inf, 1, listing, kind=kind, runner=runner))


def choices(names, needs=DESIGNER_NEEDS):
    for values in itertools.product((False, True), repeat=len(names)):
        chosen = dict(zip(names, values))
        if any(chosen.get(name) and not chosen[other] for name, other in needs.items()):
            continue
        yield chosen


def of_one_command():
    """The two sides of every design of a one command, with a contract and without: (what the lock calls it,
    what its designer reads of the shared entries for one choice of its own conditions, what a review of its
    files reads for one of its own, the names of the review's own conditions)."""
    for kind, runner in designs():
        for graph in (False, True):
            yield (named(kind, runner) + (" with a contract" if graph else " without a contract"),
                   lambda own, kind=kind, graph=graph, runner=runner: designer(kind, graph, own, runner),
                   lambda own, kind=kind, graph=graph, runner=runner: reviewer(kind, graph, own, runner), REVIEWER_OWN,
                   # The benchmark file at stake, by its language. A designer of pytest files that is asked for
                   # performance files writes a Python one; a designer of vitest or Jest files one of ES modules,
                   # where its leaf's benchmark files are such. A review holds one of ES modules where a file
                   # says so (in a review of pytest files: that of a leaf with a command of its own, whose
                   # designer is a Node design's), and else a Python one where a performance file is among its files.
                   {"designer": lambda own, kind=kind: (
                        held_for() if kind == ecosystems.PYTHON and own["performance"] else
                        held_for(languages.NODE) if kind != ecosystems.PYTHON and own["performance"] and own["benchmarks"]
                        else set()),
                    "reviewer": lambda own: (held_for(languages.NODE) if own["performance"] and own["benchmarks"]
                                             else held_for() if own["performance"] else set())})


def of_compiled_leaves():
    """The same for a leaf of each compiled language beside each of those designs: its designer is given the
    language, and the review of its files the language beside the one command's ecosystem and runner (which
    for a design without a one command are Python's and none). No file of such a review is a benchmark file
    of ES modules: what its files name is their compiled language."""
    for language in compiled():
        for kind, runner in designs():
            for graph in (False, True):
                yield (language + " beside " + named(kind, runner) + (" with a contract" if graph else " without a contract"),
                       lambda own, language=language, graph=graph: designer(language, graph, own),
                       lambda own, kind=kind, graph=graph, runner=runner, language=language: reviewer(
                           kind, graph, own, runner, language),
                       tuple(name for name in REVIEWER_OWN if name != "benchmarks"),
                       # The benchmark file at stake is one of the compiled language: for a session that is asked
                       # for performance files, and for a review that holds one.
                       {"designer": lambda own, language=language: held_for(language) if own["performance"] else set(),
                        "reviewer": lambda own, language=language: held_for(language) if own["performance"] else set()})


def of_own_commands():
    """The same for a leaf that is asked with a command of its own, of each designed runner that is not pytest,
    in a design whose one command starts pytest or that has none (the review of a design's files is given
    Python's ecosystem and no runner in both, so one pair stands for the two), with a contract and without. Its
    designer is told the ecosystem and the runner of the leaf's command. The review of its files is told
    neither: it reads both off the file (its ``apart``, and its check, which is that command with the file),
    and takes the list for the files of such a command."""
    for kind, runner in designs():
        if kind == ecosystems.PYTHON:
            continue
        for graph in (False, True):
            yield ("a leaf's own " + named(kind, runner) + " beside pytest or no one command"
                   + (" with a contract" if graph else " without a contract"),
                   lambda own, kind=kind, graph=graph, runner=runner: designer(kind, graph, own, runner),
                   lambda own, kind=kind, graph=graph, runner=runner: reviewer(
                       ecosystems.PYTHON, graph, own, None, apart=(kind, runner)), REVIEWER_OWN,
                   # The benchmark file at stake is one of ES modules: for a session that is asked for them, and
                   # for a review that holds one. A review whose performance file names no such language reads
                   # what holds for a Python one, as every review does.
                   {"designer": lambda own: held_for(languages.NODE) if own["performance"] and own["benchmarks"] else set(),
                    "reviewer": lambda own: (held_for(languages.NODE) if own["performance"] and own["benchmarks"]
                                             else held_for() if own["performance"] else set())})


def one_sided(pairs=of_one_command, paired=None):
    """Where a designer and the reviews of one design differ in the shared entries they read, as
    sentences, and the entries both sides read somewhere. Nothing where each design's two sides read
    the same, whatever else either is told. ``pairs``: the designs it looks at, each with its two sides
    (of_one_command: every design of a one command; of_compiled_leaves: a leaf of a compiled language in one).
    The entries of PAIRED are left out here: each reading of a side is noted in ``paired``, where a list is
    given, as (the design, the side, the entries of that kind that hold for the benchmark file at stake for
    it, its own conditions, the entries of that kind it read), for mispaired to judge."""
    found, read = [], set()
    for where, designing, reviewing, reviewed, stake in pairs():
        sides = {}
        for side, build, names, needs in (("designer", designing, DESIGNER_OWN, DESIGNER_NEEDS),
                                          ("reviewer", reviewing, reviewed, REVIEWER_NEEDS)):
            seen = []
            for own in choices(names, needs):
                entries = build(own)
                if paired is not None:
                    paired.append((where, side, stake[side](own), own,
                                   {key: said for key, said in entries.items() if key.startswith(PAIRED)}))
                seen.append((own, {key: said for key, said in entries.items() if not key.startswith(PAIRED)}))
            sides[side] = seen[0][1]
            for own, entries in seen[1:]:
                for key in sorted(set(entries) ^ set(seen[0][1])):
                    found.append("%s: the %s reads %s only %s %s" % (
                        where, side, key, "with" if key in entries else "without",
                        ", ".join(name for name, value in own.items() if value)))
                found += ["%s: the %s reads %s in other words with %s" % (where, side, key, ", ".join(
                    name for name, value in own.items() if value)) for key in sorted(set(entries) & set(seen[0][1]))
                    if entries[key] != seen[0][1][key]]
        for key in sorted(set(sides["designer"]) ^ set(sides["reviewer"])):
            found.append("%s: only the %s reads %s" % (where, "designer" if key in sides["designer"] else "reviewer", key))
        found += ["%s: the two sides read %s in other words" % (where, key)
                  for key in sorted(set(sides["designer"]) & set(sides["reviewer"]))
                  if sides["designer"][key] != sides["reviewer"][key]]
        read |= set(sides["designer"]) & set(sides["reviewer"])
    return found, read


def mispaired(seen):
    """Where an entry of PAIRED is read otherwise than by both sides exactly where a benchmark file it holds
    for is at stake, as sentences, and the entries of that kind that both sides read. ``seen``: what
    one_sided noted of each reading. Such an entry is read by a side where a benchmark file of its language
    is at stake for it and nowhere else, whatever else the side is told; in the same words wherever it is
    read; and by a designer and by a reviewer."""
    found, words, sides = [], {}, {}
    keys = sorted({key for _, _, stake, _, entries in seen for key in {*stake, *entries}})
    for where, side, stake, own, entries in seen:
        told = ", ".join(name for name, value in own.items() if value) or "nothing more"
        found += ["%s: the %s %s %s with %s" % (where, side, "does not read" if key in stake else "reads", key, told)
                  for key in keys if (key in entries) != (key in stake)]
        for key, said in entries.items():
            if words.setdefault(key, said) != said:
                found.append("%s: the %s reads %s in other words with %s" % (where, side, key, told))
            sides.setdefault(key, set()).add(side)
    found += ["only the %s reads %s" % (", ".join(sorted(read)), key) for key, read in sorted(sides.items()) if len(read) < 2]
    return found, {key for key, read in sides.items() if len(read) == 2}


class SharedEntries(unittest.TestCase):
    def test_the_designer_and_the_reviewer_of_one_design_read_the_same_shared_entries(self):
        paired = []
        found, read = one_sided(paired=paired)
        self.assertEqual(found, [])
        # A leaf of a compiled language beside any of those designs: its designer and the review of its files.
        beside, both = one_sided(of_compiled_leaves, paired)
        self.assertEqual(beside, [])
        self.assertTrue(both)
        # A leaf with a command of its own of each designed runner, beside a pytest command or none: its designer,
        # which is told the two of that command, and the review of its files, which reads them off the file.
        apart, also = one_sided(of_own_commands, paired)
        self.assertEqual(apart, [])
        self.assertTrue(also)
        # What holds for a benchmark file, by its language: read by each side exactly where a file of that
        # language is at stake for it, in the same words, and by both.
        wrong, timed = mispaired(paired)
        self.assertEqual(wrong, [])
        self.assertTrue(timed)
        read |= timed
        # An entry of this kind that the two sides do not both read is read some other way, which this lock does not
        # see: the two sides of a design of the one command, or the two sides of a leaf of a compiled language (the
        # grounds and the refusals of such a language's files are read by nobody else).
        shared = {key: entry for key, entry in prompts.entries().items() if key.startswith(SHARED)}
        self.assertEqual(set(shared) - read - both, set(), "shared entries that the two sides of no design both read")
        for key, entry in shared.items():
            self.assertLessEqual({"test_designer", "test_reviewer"}, set(entry["roles"]), key)

    def test_the_reviewer_of_left_out_tests_reads_what_the_contract_adds_for_both_sides(self):
        # It judges whether an original test may be left out, not a designed file: of the shared entries it
        # reads the ones a contract adds to both sides (how the contract's list reads), under the same three facts.
        for kind, runner in designs():
            plain = dict.fromkeys(DESIGNER_OWN, False)
            added = {key: text for key, text in designer(kind, True, plain, runner).items()
                     if key not in designer(kind, False, plain, runner)}
            with self.subTest(kind=kind, runner=runner):
                self.assertEqual(exclusions(kind, True, runner), added)
                self.assertEqual(exclusions(kind, False, runner), {})
        self.assertTrue(any(exclusions(kind, True, runner) for kind, runner in designs()))
        # And what a contract adds is not the same for every runner: the form a file of Jest's takes an export in.
        added = {runner: set(exclusions(ecosystems.NODE, True, runner)) for runner in leaf_test_design.designed_runners(ecosystems.NODE)}
        self.assertLess(added["vitest"], added["jest"])

    def test_the_runner_of_a_design_is_one_fact_for_both_sides(self):
        # A design of Jest files read what a vitest file is on both sides, and its reviewer was told no runner
        # at all. Both builders take the runner, and the entries of a runner are read by the sessions of
        # that runner's designs alone, on both sides or on neither.
        plain = dict.fromkeys(DESIGNER_OWN, False)
        review = dict.fromkeys(REVIEWER_OWN, False)
        by_runner = {}
        for kind, runner in designs():
            for graph in (False, True):
                read = designer(kind, graph, plain, runner)
                self.assertEqual(read, reviewer(kind, graph, review, runner), named(kind, runner))
                by_runner.setdefault((kind, runner), {}).update(read)
        vitest, jest = by_runner[ecosystems.NODE, "vitest"], by_runner[ecosystems.NODE, "jest"]
        self.assertTrue(set(vitest) - set(jest) and set(jest) - set(vitest) and set(vitest) & set(jest))
        # What a runner's own entries say names that runner's files, and what both read names neither.
        for own, other, files in ((vitest, jest, "vitest files"), (jest, vitest, "Jest files")):
            alone = {key: text for key, text in own.items() if key not in other}
            self.assertTrue(any("The test files of this design are " + files in text for text in alone.values()), files)
            for key, text in own.items():
                self.assertNotIn("Jest file" if files == "vitest files" else "vitest file", text, key)
        for key in set(vitest) & set(jest):
            self.assertEqual(vitest[key], jest[key], key)
            for word in ("vitest", "Jest", "jest.", "vi."):
                self.assertNotIn(word, vitest[key], key)
        # A builder that is given no runner writes for the ecosystem's default, as before there was a second.
        for kind in kinds():
            default = leaf_test_design.designed_runners(kind)[0]
            for graph in (False, True):
                self.assertEqual(leaf_test_design._designer_prompt(60, graph, kind=kind),
                                 leaf_test_design._designer_prompt(60, graph, kind=kind, runner=default))
                self.assertEqual(leaf_test_design._reviewer_prompt(graph=graph, earlier=True, kind=kind),
                                 leaf_test_design._reviewer_prompt(graph=graph, earlier=True, kind=kind, runner=default))
                self.assertEqual(leaf_test_design._exclusion_reviewer_prompt(graph, kind=kind),
                                 leaf_test_design._exclusion_reviewer_prompt(graph, kind=kind, runner=default))
        # And every runner whose files a design writes has its words: none reads another runner's.
        self.assertEqual({runner for _, runner in designs() if runner}, {"vitest", "jest"})
        with self.assertRaises(KeyError):
            leaf_test_design._reviewer_prompt(kind=ecosystems.NODE, runner="mocha")

    def test_every_function_that_joins_a_shared_entry_is_one_the_lock_reads(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        functions = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}

        def calls(node):
            return {item.func.id for item in ast.walk(node) if isinstance(item, ast.Call) and isinstance(item.func, ast.Name)}
        names = {name: {item.value for item in ast.walk(node) if isinstance(item, ast.Constant)
                        and isinstance(item.value, str) and item.value.startswith(SHARED) and item.value in prompts.entries()}
                 for name, node in functions.items()}
        joins = {name for name, ids in names.items() if ids}
        self.assertTrue(joins)
        # No builder names such an entry itself (the grounds of a compiled language's files are joined by the
        # helper that joins every design's: the lock reads those texts in of_compiled_leaves). Whatever names one
        # is a helper of the builders: they call it, and nothing else does.
        self.assertEqual({name: names[name] for name in joins & BUILDERS}, {})
        helpers = joins - BUILDERS
        self.assertTrue(helpers)
        self.assertEqual({name for name, node in functions.items() if calls(node) & helpers}, BUILDERS)
        # No other module of the package reads an entry of this kind.
        for path in SOURCE.parent.rglob("*.py"):
            if path != SOURCE and path.name != "prompt_text_readers.py":
                for key in prompts.entries():
                    if key.startswith(SHARED):
                        self.assertNotIn('"' + key + '"', path.read_text(encoding="utf-8"), path.name)

    def test_the_design_gives_both_sides_the_three_facts_from_one_place(self):
        # The lock calls the builder and the reviews with ``graph``, the ecosystem and the runner, and for a
        # leaf of a compiled language with that language; a design gives its two sides the same only as long
        # as it reads for each side what it reads for the other.
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        design = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "design_tests")

        def calls(name, scope=design):
            return [node for node in ast.walk(scope) if isinstance(node, ast.Call) and ast.unparse(node.func) == name]

        def keyword(call, name):
            return next((ast.unparse(item.value) for item in call.keywords if item.arg == name), None)

        def returned(name):
            """What the design's own function ``name`` returns, as written."""
            inner = next(node for node in ast.walk(design) if isinstance(node, ast.FunctionDef) and node.name == name)
            return [ast.unparse(node.value) for node in ast.walk(inner) if isinstance(node, ast.Return)]

        def assigned(name, scope=design):
            return [ast.unparse(node.value) for node in ast.walk(scope) if isinstance(node, ast.Assign)
                    and [ast.unparse(target) for target in node.targets] == [name]]
        (built,), reviews, left_out = calls("_designer_prompt"), calls("_review"), calls("_review_exclusions")
        # A designer is told of its leaf's files: the language of a leaf of a compiled language (spoken), else
        # the ecosystem and the runner of the command the leaf is asked with (asked_as): the leaf's own where it
        # has one, else the design's one command, of which the design keeps the two as ``written`` and ``form``.
        self.assertEqual((ast.unparse(built.args[1]), keyword(built, "kind"), keyword(built, "runner")),
                         ("graph", "spoken(leaf) or asked_as(leaf)[0]",
                          "asked_as(leaf)[1]['runner'] if asked_as(leaf)[1] and leaf not in compiled else None"))
        self.assertEqual(returned("spoken"), ["compiled[leaf]['language'] if leaf in compiled else None"])
        self.assertEqual(returned("asked_as"),
                         ["(designed_for(own[leaf]), form_of(own[leaf])) if leaf in own else (written, form)"])
        # The command a leaf is asked with, of which its files' checks are made; and the language of its
        # benchmark files, which is the compiled language of a leaf that has one.
        self.assertEqual(returned("command"),
                         ["compiled[leaf]['test'] if leaf in compiled else own[leaf] if leaf in own else template"])
        self.assertEqual(returned("timed_in"), ["spoken(leaf) or (languages.NODE if leaf in es_timed else None)"])
        runner = "form['runner'] if form else None"  # the runner of the one command's form, None for pytest files
        self.assertTrue(reviews and left_out)
        # A review is given the list of the contract's names and the one command's two (Python's where the design
        # has no one command: every file is then one that says itself what it is, below).
        for call in (*reviews, *left_out):
            self.assertEqual((ast.unparse(call.args[7]), keyword(call, "kind"), keyword(call, "runner")),
                             ("listing", "written or ecosystems.PYTHON", runner), ast.unparse(call)[:80])
        # The review of a design's files is also given the list for the files of the leaves with a command of
        # their own, under the ecosystem their designers were told (asked_as): what the contract fixes of the
        # project's exports, there exactly where the job has a contract and such a leaf.
        for call in reviews:
            self.assertEqual(keyword(call, "listings"),
                             "{asked_as(leaf)[0]: own_listing for leaf in own} if own_listing else None")
        self.assertEqual(assigned("own_listing"), ["{EXTERNAL_NAMES_FILE: ''.join((name + '\\n' for name in own_exports))} "
                                                   "if own_exports is not None else None"])
        (own_exports,) = assigned("own_exports")
        self.assertTrue(own_exports.endswith(" if graph and own else None"), own_exports)
        # Both are read from the one command for a test file, once.
        for name, source in (("written", "designed_for(template) if template is not None else None"),
                             ("form", "form_of(template) if template is not None else None")):
            self.assertEqual(assigned(name), [source])
        self.assertEqual(list(inspect.signature(leaf_test_design._review).parameters)[7], "listing")
        self.assertEqual(list(inspect.signature(leaf_test_design._review_exclusions).parameters)[7], "listing")
        # That list is there exactly where the job has a contract: the fact the designer is given as ``graph``.
        given = [(node, ast.unparse(node.value)) for node in ast.walk(design) if isinstance(node, ast.Assign)
                 and [ast.unparse(target) for target in node.targets] == ["listing"]]
        first = [text for node, text in given if isinstance(node.value, ast.IfExp)]
        self.assertEqual(len(first), 1)
        self.assertTrue(first[0].endswith(" if graph else None"), first[0])
        for node, text in given:
            if not isinstance(node.value, ast.IfExp):  # for another ecosystem's files: the same list, in their form
                above = next(item for item in ast.walk(design) if isinstance(item, ast.If) and node in item.body)
                self.assertEqual(ast.unparse(above.test), "exports is not None")
        exports = assigned("exports")
        self.assertEqual(len(exports), 1)
        self.assertTrue(exports[0].endswith(" if graph and written not in (None, ecosystems.PYTHON) else None"), exports[0])
        # And each review hands its builder those three as it got them. The review of a design's files does so
        # for the files of the one command; a file of a compiled language names that language, and a file of a
        # leaf with a command of its own carries that command's ecosystem (``apart``) and, in its check, the
        # command's words, which name the runner: the review of such files is told what the files say.
        review = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_review")
        (call,) = calls("_reviewer_prompt", review)
        self.assertEqual({name: keyword(call, name) for name in ("graph", "kind", "runner", "language")},
                         {"graph": "bool(named)", "kind": "batch[0].get('apart') or kind", "language": "language",
                          "runner": "(form_of(batch[0]['check']) or {}).get('runner') if batch[0].get('apart') else runner"})
        self.assertEqual((assigned("language", review), assigned("sort", review), assigned("named", review)),
                         (["compiled_language(batch[0])"], ["language or batch[0].get('apart')"],
                          ["(listings or {}).get(sort) if sort else listing"]))
        scope = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_review_exclusions")
        (call,) = calls("_exclusion_reviewer_prompt", scope)
        graph = keyword(call, "graph") or ast.unparse(call.args[0])
        self.assertEqual((graph, keyword(call, "kind"), keyword(call, "runner")), ("bool(listing)", "kind", "runner"))
        # What a file says is what its designer was told. The language is the one spoken gave, and the entry of
        # a compiled language's file names it: of a test file, of a scenario file, and of a performance file
        # through timed_in. Every file of a leaf with a command of its own that runs under that command carries
        # the ecosystem asked_as gave, and its check is made of its leaf's command, whose words name the runner.
        self.assertEqual(assigned("language"), ["spoken(leaf)"])
        files = [ast.unparse(call.args[0]) for call in sorted(calls("candidates.append"), key=lambda call: call.lineno)]
        tests = [entry for entry in files if "'scenario': True" not in entry and "**found" not in entry]
        scenarios = [entry for entry in files if "'scenario': True" in entry]
        (measured,) = [entry for entry in assigned("found") if "'performance': kind" in entry]
        self.assertEqual((len(tests), len(scenarios)), (2, 2))  # of each kind a compiled language's, then any other leaf's
        for entry in (tests[0], scenarios[0]):
            self.assertIn("'language': language", entry)
        self.assertIn("**({'language': timed_in(leaf)} if timed_in(leaf) else {})", measured)
        self.assertIn("**({'apart': asked_as(leaf)[0]} if leaf in own else {})", tests[1])
        for entry in tests:
            self.assertIn("'check': _check(command(leaf), leaf, test, numbered())", entry)
        # And the ecosystem is carried by EVERY file of a leaf with a command of its own that runs under that
        # command, of whatever kind (a test, a scenario, a performance file): one that does not carry it is
        # reviewed by the one command's instructions, which its designer never read. A test file and a scenario
        # file of such a leaf always run under its command. A performance file does where the leaf's benchmark
        # generator is not the native one: its check is then made of the leaf's command, and a count file's and
        # a native benchmark file's of the one command, whatever the leaf.
        carried = "**({'apart': asked_as(leaf)[0]} if leaf in own else {})"
        self.assertEqual([entry[:72] for entry in (tests[1], scenarios[1]) if carried not in entry], [],
                         "files of a leaf with a command of its own that do not carry its ecosystem to their review")
        self.assertIn("'check': _scenario_check(command(leaf), started, leaf, test, numbered())", scenarios[1])
        under_own = ast.unparse(ast.parse(
            "{**({'apart': asked_as(leaf)[0]} if leaf in own and not generator(leaf).native else {})}", mode="eval").body)[1:-1]
        self.assertIn(under_own, measured)
        self.assertTrue(any("if generator(leaf).native else generator(leaf).check(command(leaf), " in ast.unparse(call.args[0])
                            for call in calls("benchmarks.append")))
        # And only there: a count file and a native benchmark file are started by the one command, and their
        # entries carry no ecosystem of a leaf's own. (One that did would be reviewed, and a count file tried, as
        # a file of a command it does not run under.)
        (count,) = [entry for entry in files if "**found" in entry]
        self.assertEqual(count, "{**found, 'check': _count_check(template, leaf, test, suffix)}")
        self.assertTrue(any("'check': kernel.benchmark_check(template, starts, " in ast.unparse(call.args[0])
                            for call in calls("benchmarks.append")))

    def test_the_conditions_are_the_builders_own(self):
        # A new parameter of a builder is a new condition under which it may read an entry: it has to be
        # placed here before the lock can say anything of it.
        self.assertEqual(set(inspect.signature(leaf_test_design._designer_prompt).parameters),
                         {*COMMON, *DESIGNER_OWN, *NO_CONDITION})
        self.assertEqual(set(inspect.signature(leaf_test_design._reviewer_prompt).parameters),
                         {*COMMON, LANGUAGE, *REVIEWER_OWN})
        self.assertEqual(set(inspect.signature(leaf_test_design._exclusion_reviewer_prompt).parameters), set(COMMON))
        self.assertEqual(set(kinds()), {ecosystems.PYTHON, ecosystems.NODE})
        self.assertEqual(designs(), [(ecosystems.PYTHON, None), (ecosystems.NODE, "vitest"), (ecosystems.NODE, "jest")])
        self.assertEqual(compiled(), [languages.CPP, languages.RUST, languages.GO])
        self.assertEqual((len(list(choices(DESIGNER_OWN))), len(list(choices(REVIEWER_OWN, REVIEWER_NEEDS)))), (96, 40))
        # The lock looks at every design of a one command, at a leaf of every compiled language beside each, and
        # at a leaf with a command of its own of each designed runner that is not pytest.
        self.assertEqual((len(list(of_one_command())), len(list(of_compiled_leaves())), len(list(of_own_commands()))),
                         (6, 18, 4))


class TheLockItself(unittest.TestCase):
    """The lock over builders that are made to differ: it has to see each way an entry can be one-sided."""

    ENTRY = SHARED + "made_up"
    TEXT = "A rule that both sides hold, made up for this test."

    def setUp(self):
        real, real_render = prompts.text, prompts.render
        patcher = patch.object(prompts, "text", lambda key: self.TEXT if key == self.ENTRY else real(key))
        patcher.start()
        self.addCleanup(patcher.stop)
        # The same entry with a slot, for the test of two renderings: what fills it is said after the text.
        patcher = patch.object(prompts, "render", lambda key, /, **values: self.TEXT + " Said to " + values["who"] + "."
                               if key == self.ENTRY else real_render(key, **values))
        patcher.start()
        self.addCleanup(patcher.stop)
        real_entries = prompts.entries
        patcher = patch.object(prompts, "entries", lambda: {**real_entries(), self.ENTRY: {
            "roles": ["test_designer", "test_reviewer"], "title": "Made up", "slots": {}, "text": self.TEXT}})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.designer, self.reviewer = leaf_test_design._designer_prompt, leaf_test_design._reviewer_prompt

    def differences(self, designer=None, reviewer=None, pairs=of_one_command):
        """What the lock finds with the made-up entry after each builder's prompt where its function says so
        (given the builder's arguments by name), in the designs ``pairs`` gives."""
        def with_entry(build, wanted):
            names = list(inspect.signature(build).parameters)

            def made(*positional, **named):
                prompt = build(*positional, **named)
                extra = wanted({**dict(zip(names, positional)), **named}) if wanted else None
                return prompt + "\n\n" + extra if extra else prompt
            return made
        with patch.object(leaf_test_design, "_designer_prompt", with_entry(self.designer, designer)), \
                patch.object(leaf_test_design, "_reviewer_prompt", with_entry(self.reviewer, reviewer)):
            return one_sided(pairs)

    def read(self, arguments):
        return prompts.text(self.ENTRY)

    def test_an_entry_both_sides_read_in_every_design_is_no_difference(self):
        found, shared = self.differences(self.read, self.read)
        self.assertEqual(found, [])
        self.assertIn(self.ENTRY, shared)

    def test_an_entry_one_side_drops_is_found(self):
        found, _ = self.differences(designer=self.read)
        self.assertEqual(len(found), 6)  # each design (pytest, vitest and Jest files), with a contract and without
        self.assertIn("python without a contract: only the designer reads " + self.ENTRY, found)
        found, _ = self.differences(reviewer=self.read)
        self.assertIn("node (vitest) with a contract: only the reviewer reads " + self.ENTRY, found)
        self.assertIn("node (jest) with a contract: only the reviewer reads " + self.ENTRY, found)

    def test_an_entry_under_one_of_the_three_facts_of_the_job_is_no_difference(self):
        def with_contract(arguments):
            return prompts.text(self.ENTRY) if arguments.get("graph") else None

        def of_node(arguments):
            return prompts.text(self.ENTRY) if arguments.get("kind") == ecosystems.NODE else None

        def of_jest(arguments):
            return prompts.text(self.ENTRY) if arguments.get("runner") == "jest" else None
        self.assertEqual(self.differences(with_contract, with_contract)[0], [])
        self.assertEqual(self.differences(of_node, of_node)[0], [])
        self.assertEqual(self.differences(of_jest, of_jest)[0], [])
        found, _ = self.differences(with_contract, of_node)
        self.assertIn("python with a contract: only the designer reads " + self.ENTRY, found)
        self.assertIn("node (vitest) without a contract: only the reviewer reads " + self.ENTRY, found)
        self.assertFalse([item for item in found if item.startswith("node (vitest) with a contract")])
        # An entry that one side reads for every Node design and the other for Jest's alone is one-sided for vitest's.
        found, _ = self.differences(of_node, of_jest)
        self.assertEqual(sorted(found), ["node (vitest) with a contract: only the designer reads " + self.ENTRY,
                                         "node (vitest) without a contract: only the designer reads " + self.ENTRY])

    def test_an_entry_for_the_files_of_a_compiled_language_is_one_fact_given_to_each_side_in_its_own_way(self):
        # The designer's builder is given the language of a compiled leaf as its ``kind``, a review's as ``language``.
        def designing(arguments):
            return prompts.text(self.ENTRY) if arguments.get("kind") in compiled() else None

        def reviewing(arguments):
            return prompts.text(self.ENTRY) if arguments.get("language") else None
        found, _ = self.differences(designer=designing, pairs=of_compiled_leaves)
        self.assertEqual(len(found), 18)  # a leaf of each language beside each design, with a contract and without
        self.assertIn("cpp beside node (jest) with a contract: only the designer reads " + self.ENTRY, found)
        found, shared = self.differences(designing, reviewing, pairs=of_compiled_leaves)
        self.assertEqual(found, [])
        self.assertIn(self.ENTRY, shared)

    def test_an_entry_under_what_only_one_side_is_told_is_found_also_where_both_have_a_parameter_of_that_name(self):
        # "earlier" is another fact on each side: a session that starts from refused files, a file that answers
        # a veto. An entry both builders read under it is read by designers whose reviewers do not read it.
        for name in ("earlier", "scenarios", "migration", "performance"):
            def under(arguments, name=name):
                return prompts.text(self.ENTRY) if arguments.get(name) else None
            found, _ = self.differences(under, under)
            with self.subTest(name=name):
                self.assertTrue(found)
                self.assertTrue(any("the designer reads " + self.ENTRY + " only with" in item for item in found), found)
                self.assertTrue(any("the reviewer reads " + self.ENTRY + " only with" in item for item in found), found)

        def revising(arguments):
            return prompts.text(self.ENTRY) if arguments.get("revision") else None
        found, _ = self.differences(designer=revising, reviewer=self.read)
        self.assertTrue(any("the designer reads " + self.ENTRY + " only with revision" in item for item in found), found)

    def test_an_entry_a_builder_takes_and_leaves_out_of_its_prompt_is_not_held(self):
        def dropped(arguments):
            prompts.text(self.ENTRY)  # taken from the catalog, and not put into the prompt
            return None
        found, _ = self.differences(self.read, dropped)
        self.assertIn("python without a contract: only the designer reads " + self.ENTRY, found)

    def test_an_entry_the_two_sides_read_in_other_words_is_found(self):
        # An entry with a slot that each side fills otherwise is one id and two texts.
        def said_to(who):
            return lambda arguments: prompts.render(self.ENTRY, who=who)
        found, _ = self.differences(said_to("a designer"), said_to("a reviewer"))
        self.assertIn("python without a contract: the two sides read " + self.ENTRY + " in other words", found)
        self.assertEqual(self.differences(said_to("both"), said_to("both"))[0], [])

    def test_an_entry_on_a_benchmark_file_is_held_to_where_such_a_file_is_at_stake_on_each_side(self):
        # What one_sided leaves to mispaired: an entry of PAIRED is read by a side exactly where a benchmark file
        # it holds for is at stake for it, in the same words, and by both sides.
        key, said = PAIRED + "made_up", "A rule of such a file."
        asked, plain = {"performance": True}, {"performance": False}
        right = [("a design", "designer", {key}, asked, {key: said}), ("a design", "designer", set(), plain, {}),
                 ("a design", "reviewer", {key}, asked, {key: said}), ("a design", "reviewer", set(), plain, {})]
        self.assertEqual(mispaired(right), ([], {key}))
        self.assertEqual(mispaired([])[1], set())
        # Read where no such file is at stake; not read where one is, so by one side alone; read in other words.
        self.assertEqual(mispaired([*right[:3], ("a design", "reviewer", set(), plain, {key: said})])[0],
                         ["a design: the reviewer reads " + key + " with nothing more"])
        self.assertEqual(mispaired([*right[:2], ("a design", "reviewer", {key}, asked, {}), right[3]])[0],
                         ["a design: the reviewer does not read " + key + " with performance", "only the designer reads " + key])
        self.assertEqual(mispaired([*right[:2], ("a design", "reviewer", {key}, asked, {key: said + " More."}), right[3]])[0],
                         ["a design: the reviewer reads " + key + " in other words with performance"])
        # And one_sided says nothing of such an entry, whichever side reads it: it notes the readings.
        noted = []
        found, _ = one_sided(lambda: [("a design", lambda own: {key: said} if own["performance"] else {}, lambda own: {},
                                       REVIEWER_OWN, {"designer": lambda own: {key} if own["performance"] else set(),
                                                      "reviewer": lambda own: {key} if own["performance"] else set()})], noted)
        self.assertEqual(found, [])
        self.assertTrue(any("only the designer reads " + key == line for line in mispaired(noted)[0]))


if __name__ == "__main__":
    unittest.main()
