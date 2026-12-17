# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a designer's two check programs say stays in the programs; the prompt catalog copies their forbidden calls.

The rules a designed file obeys before it runs are two modules, design_static (pytest files) and
design_static_es (vitest files), and each is also written into a designer's workspace as a program,
where no catalog can be read. So no text moved out of them when the texts a designer is told from
code moved into the catalog: the modules keep every byte. Of the one text of each that a designer's
prompt says too, its forbidden calls, the catalog holds a copy, which prompt_views.program_copies
holds equal to the program. TEXTS is each text the programs tell a designer as the program wrote it
when those texts moved, with its %d and %s places; a row's name is the id under which the catalog
held a copy of every one of them for a time (COPIES are the ones it holds). Whoever changes one on
purpose changes the program and its row here, and of the forbidden calls the copy in the catalog,
and this file then says what was changed.
"""

import ast
import contextlib
import io
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

from nanolize import design_static, design_static_es, leaf_test_design, prompt_views, prompts

PYTHON = design_static.SCRIPT + " (design_static.py)"
VITEST = design_static_es.SCRIPT + " (design_static_es.py)"
TEXTS = {
    PYTHON: {
        "test_designer.forbidden_calls":
            "a function or method named setattr, delattr, setitem, delitem, patch, system, popen, exec, eval or "
            "__import__, on anything: the builtins, os.system, pytest's monkeypatch and mock objects, and any "
            "other object alike; only platform.system() and an object's eval() or exec() without arguments are not "
            "meant",
        "test_designer.feedback.static.wrong_name":
            "has a name that is not ASCII letters, digits and underscores, or is longer than %d characters",
        "test_designer.feedback.static.after_test":
            "carries the name of a test of the original: name a case for the behavior it shows, not after a test",
        "test_designer.feedback.static.too_many_scenario_functions":
            "%d scenario functions; a file holds at most %d: put the others into another file",
        "test_designer.feedback.static.too_many_benchmark_functions":
            "%d bench_ functions; a file holds at most %d: put the others into another file",
        "test_designer.feedback.static.measured_without_description":
            "functions without a docstring of one sentence (at most %d characters) that says what work is "
            "measured: %s",
        "test_designer.feedback.static.invalid_path":
            "invalid_path: a designed file is named test_<name>.py, or scenario_<name>.py for a scenario file, "
            "with lowercase letters, digits and underscores",
        "test_designer.feedback.static.dynamic_read":
            "outside_external_contract: %s: an attribute of a project name that is read by a name only known when "
            "the file runs (getattr or hasattr with a name that is not written out, vars(), __dict__) is covered "
            "by the external contract only where it is read from a listed name",
        "test_designer.feedback.static.performance_unchecked":
            "(not checked here, of a performance file: what a docstring says, which claim the answer names for "
            "each bench_ function, whether this job takes a count file at all, whether the project's own patterns "
            "collect the file as a test file, and how many timed functions the job still accepts)",
        "test_designer.feedback.static.performance_form_unchecked":
            "(the form of a performance file is not checked here: its functions, their docstrings, its name)",
        "test_designer.feedback.static.usage":
            "usage: python %s FILE ...   (the designed files to check, by their paths in this workspace)",
        "test_designer.feedback.static.closing, test_designer.feedback.static.closing.unsaid":
            "These are the rules the harness applies to a file before it runs it; it applies them itself to what "
            "you answer with. They say nothing of what only a run shows (passing on the original, repeating, the "
            "time, the knockout of the leaf), and of an external contract only what a file reads from the project "
            "by a name that is known when it runs and not before.",
    },
    VITEST: {
        "test_designer.vitest.forbidden_calls":
            "a function or method named mock, doMock, unmock, doUnmock, spyOn, stubGlobal, stubEnv, "
            "defineProperty, defineProperties, setPrototypeOf, createRequire, dlopen, binding or getBuiltinModule, "
            "or one that Jest has to replace a module or to run a test again (setMock, unstable_mockModule, "
            "unstable_unmockModule, enableAutomock, autoMockOn, dontMock, deepUnmock, replaceProperty, "
            "createMockFromModule, genMockFromModule, onGenerateMock, retryTimes), "
            "on anything (vi, jest, Object, Reflect, process and any other object alike), also with type arguments, "
            "under another name an import gives it, through call, apply or bind, or reached with brackets "
            "(x['mock']); a member named constructor or require, called on anything, also through call, apply or "
            "bind; eval, Function, fetch, WebSocket, XMLHttpRequest and EventSource, called or made with new, by "
            "their own name or as a member of globalThis, and written in any other way than in a type (a type "
            "argument, a type alias, after as or satisfies, the type of a variable or of a parameter), after "
            "typeof or instanceof, as the argument of expect.any(), of toBeInstanceOf() or of another matcher of "
            "expect(...), or before a member other than call, apply and bind (so never assigned, passed on, put in "
            "parentheses or followed by brackets); vi, vitest, jest, process, Reflect, Object, require, "
            "globalThis, global, window and self written in any other way than before a call or before a member's "
            "name other than call, apply and bind (Reflect.apply is that object's own function), in a type, after "
            "typeof or instanceof or, for Object, as such an argument (so no require.call(), no vi['mock'], no "
            "const { stubGlobal } = vi, no second name for one of them); Reflect.set; and vi.importActual, "
            "vi.importMock, jest.requireActual or jest.requireMock of one of the modules named above or of a name "
            "only a run knows, or written in any "
            "other way than a plain call with a plain string (no vi.importActual?.(), none through call, apply or "
            "bind, none kept under a name)",
        "test_designer.feedback.static.vitest.unplaced":
            " (the project's own name, an alias, or a package that no package.json or lock file of the project "
            "lists: it names no file of the contract)",
        "test_designer.feedback.static.vitest.invalid_path":
            "invalid_path: a designed file is named <name>%s, with lowercase letters, digits and underscores "
            "before %s",
        "test_designer.feedback.static.vitest.undecided":
            "(not decided here: %s is no path. Where it is the project's own name, a name of its package.json's "
            "imports or an alias of its tsconfig.json, the harness reads it as the file it leads to and lets pass "
            "what the contract lists there; this program cannot, so import what starts with an underscore, or lies "
            "below a directory so named, by the path of its file)",
        "test_designer.feedback.static.usage":
            "usage: python3 %s FILE ...   (the designed files to check, by their paths in this workspace)",
        "test_designer.feedback.static.closing, test_designer.feedback.static.vitest.closing.unsaid":
            "These are the rules the harness applies to a file before it runs it; it applies them itself to what "
            "you answer with. They say nothing of what only a run shows (passing on the original, repeating, the "
            "time, the knockout of the leaf), and nothing of which exports of the project an external contract "
            "lets a file import.",
    },
}


COPIES = {"test_designer.forbidden_calls", "test_designer.vitest.forbidden_calls"}  # what the catalog holds a copy of
FAMILY = "test_designer.feedback.static."  # the ids the catalog held those copies under, and holds a gate's sentences under
GATES = {"cpp": "cpp.py", "rust": "rust.py", "go": "go.py"}  # the files of nanolize.compiled whose check_file renders them


def taken(source):
    """The ids that the calls prompts.text and prompts.render of the Python text ``source`` name, each read as
    the catalog reads the id of a call (prompts._named): a comment or a docstring that holds an id names none."""
    ids = set()
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"text", "render"} and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "prompts"):
            ids.update(prompts._named(node.args[0]) or [])
    return ids


def unrendered():
    """The entries of FAMILY that are a copy: one that no call of the package's code names, by the catalog's own
    reading of that code (prompts._asked: the ids of every prompts.text and prompts.render), or one that no such
    call in the gate of its language names (``taken``). A name a copy had (TEXTS) is of no gate's language."""
    named, _, _, read, _, unread = prompts._asked(files("nanolize"))
    if not read or unread:
        raise AssertionError("the package's sources could not be read: " + ", ".join(unread))
    gates = {language: taken(files("nanolize").joinpath("compiled", name).read_text(encoding="utf-8"))
             for language, name in GATES.items()}
    return [key for key in prompts.entries() if key.startswith(FAMILY) and (
        key not in named or key not in gates.get(key[len(FAMILY):].split(".")[0], ()))]


def said(program, name, *values):
    """What ``program`` says under ``name`` (a row of TEXTS), with ``values`` in its %d and %s places."""
    return TEXTS[program]["test_designer.feedback.static." + name] % values


def printed(program, *arguments):
    """(the exit status, the lines) of a check program run in this process on ``arguments``."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = program.main(list(arguments))
    return code, out.getvalue().splitlines()


class CopyTests(unittest.TestCase):
    """The catalog's copies, the programs' texts and what the programs said before are one text."""

    def test_every_copy_is_the_program_s_text_as_it_was(self):
        self.assertEqual(prompt_views.program_copies(),
                         {program: {entry: (text, text) for entry, text in texts.items() if entry in COPIES}
                          for program, texts in TEXTS.items()})

    def test_the_catalog_holds_no_copy_that_is_compared_with_no_program(self):
        compared = {entry for texts in prompt_views.program_copies().values() for entry in texts}
        self.assertEqual(compared, COPIES)
        # The other texts of the programs have no copy: a second place for a sentence that no session reads there.
        # The ids of those copies began with FAMILY, and no entry was to begin so. The gates of the compiled
        # languages took that beginning for the sentences they say of a refused file, which are no copies: the
        # gate of each language takes them from the catalog when it reads a file (compiled/cpp.py, rust.py,
        # go.py: check_file) and holds the sentence nowhere itself. So an entry of the family is one that a call
        # in the gate of its language takes, and no name under which a copy was held is of a gate's language.
        self.assertEqual(unrendered(), [])
        family = [key for key in prompts.entries() if key.startswith(FAMILY)]
        self.assertEqual({key[len(FAMILY):].split(".")[0] for key in family}, set(GATES))
        held = {name for texts in TEXTS.values() for names in texts for name in names.split(", ") if name.startswith(FAMILY)}
        self.assertEqual({name[len(FAMILY):].split(".")[0] for name in held} & set(GATES), set())
        # A copy that comes back is found: under a name it had, and under a new one of a gate's language that
        # no call names.
        back = [FAMILY + "wrong_name", FAMILY + "vitest.closing.unsaid", FAMILY + "rust.a_copy_nothing_renders"]
        self.assertTrue({FAMILY + "wrong_name", FAMILY + "vitest.closing.unsaid"} <= held)
        with patch.object(prompts, "entries", return_value=[*prompts.entries(), *back]):
            self.assertEqual(unrendered(), back)
        # An entry that a call of another file names, and no call of its language's gate, is found: the entries
        # of one gate held to another's file are, each of them.
        with patch.dict(GATES, {"rust": "go.py"}):
            self.assertEqual(unrendered(), [key for key in family if key.startswith(FAMILY + "rust.")])
        # And so is one whose id only stands in its gate's text, in a comment or a string, where no call names it.
        own = family[0]
        gate = files("nanolize").joinpath("compiled", GATES[own[len(FAMILY):].split(".")[0]]).read_text(encoding="utf-8")
        self.assertIn(own, taken(gate))
        self.assertNotIn(own, taken('"""Says ' + own + '."""\nNOTE = "' + own + '"  # "' + own + '"\n'))
        # The package's own reading of its calls and the gate's file are both asked: an entry that the first
        # no longer names is found although its gate still takes it.
        asked = prompts._asked(files("nanolize"))
        with patch.object(prompts, "_asked", return_value=(asked[0] - {own}, *asked[1:])):
            self.assertEqual(unrendered(), [own])

    def test_a_copy_or_a_program_that_was_changed_alone_is_named(self):
        entry, digests = "test_designer.forbidden_calls", prompt_views.digests()
        changed = design_static.script().replace("and any other object alike", "and every other object alike")
        with patch.object(design_static, "script", return_value=changed):
            self.assertEqual(prompt_views.program_copies()[PYTHON][entry], (None, TEXTS[PYTHON][entry]))
            with self.assertRaisesRegex(ValueError, "The prompt catalog's copy " + entry + " is not what "
                                        r"\.nanolize/check_design\.py \(design_static\.py\) says"):
                prompt_views.views()
            self.assertEqual([problem for problem in prompts.problems() if entry in problem],
                             ["A text an agent reads cannot be made: ValueError: The prompt catalog's copy " + entry
                              + " is not what " + PYTHON + " says. That program is a file of a designer's workspace "
                              "and keeps its texts: change a text there and its copy in the catalog together"])
        # An installation without its source hands no program to a designer: nothing is compared, and every view is made.
        with patch.object(design_static, "script", side_effect=OSError), \
                patch.object(design_static_es, "script", side_effect=OSError):
            self.assertEqual(prompt_views.program_copies(),
                             {program: {entry: (text, text) for entry, text in texts.items() if entry in COPIES}
                              for program, texts in TEXTS.items()})
            self.assertEqual(prompt_views.digests(), digests)


class SaidTests(unittest.TestCase):
    """What the programs and the harness make of these texts is the text as it was, with its places filled."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name)

    def write(self, name, content):
        (self.workspace / name).write_text(content, encoding="utf-8")
        return str(self.workspace / name)

    def test_the_constants_of_the_programs(self):
        self.assertEqual(design_static.FORBIDDEN_CALLS_TEXT, prompts.text("test_designer.forbidden_calls"))
        self.assertEqual(design_static_es.FORBIDDEN_CALLS_TEXT, prompts.text("test_designer.vitest.forbidden_calls"))
        self.assertEqual(design_static.WRONG_NAME, said(PYTHON, "wrong_name", design_static.MAX_CASE_NAME))
        self.assertEqual(design_static.AFTER_TEST, said(PYTHON, "after_test"))
        self.assertEqual(design_static.PERFORMANCE_UNCHECKED, said(PYTHON, "performance_unchecked"))
        self.assertEqual(design_static_es.UNPLACED, said(VITEST, "vitest.unplaced"))

    def test_the_reasons_of_a_scenario_file_and_of_a_performance_file(self):
        many = design_static.MAX_SCENARIO_FUNCTIONS + 1
        scenarios = "".join("def scenario_%d():\n    return %d\n\n\n" % (number, number) for number in range(many))
        self.assertEqual(design_static.scenario_reasons(scenarios), [
            "too_many_scenario_functions",
            said(PYTHON, "too_many_scenario_functions", many, design_static.MAX_SCENARIO_FUNCTIONS)])
        named = "def scenario_%s():\n    return 1\n" % ("a" * design_static.MAX_CASE_NAME)
        self.assertEqual(design_static.scenario_reasons(named), [
            "invalid_scenario_function", "scenario_" + "a" * design_static.MAX_CASE_NAME + " "
            + said(PYTHON, "wrong_name", design_static.MAX_CASE_NAME)])
        self.assertEqual(design_static.scenario_reasons("def scenario_test_load():\n    return 1\n", tests={"test_load"}), [
            "scenario_named_after_test",
            "scenario_test_load: each " + said(PYTHON, "after_test")])
        benchmarks = "".join("def bench_%d():\n    pass\n\n\n" % number for number in range(3))
        functions = design_static.measured_functions(benchmarks, "time")
        self.assertEqual(design_static.form_reasons(benchmarks, "time", functions, 2), [
            "too_many_benchmark_functions", said(PYTHON, "too_many_benchmark_functions", 3, 2)])
        self.assertEqual(design_static.description_reasons(functions, 300)[0], [
            "measured_without_description",
            said(PYTHON, "measured_without_description", 300, "bench_0, bench_1, bench_2")])

    def test_the_lines_of_the_program_for_pytest_files(self):
        self.assertEqual(design_static.report(self.write("notes.py", "")), (False, [said(PYTHON, "invalid_path")]))
        guess = self.write("test_guess.py", "import extra\n\n\ndef test_guess():\n    assert getattr(extra, 'ex' + 'port')\n")
        self.assertEqual(design_static.report(guess, project={"extra"}, external=set()), (False, [
            said(PYTHON, "dynamic_read", "getattr(extra, ...)")]))
        timed = self.write("bench_export.py", "import extra\n\n\ndef bench_export():\n    \"\"\"Exporting 2 once.\"\"\"\n"
                           "    extra.export(2)\n")
        self.assertEqual(design_static.report(timed), (True, [said(PYTHON, "performance_form_unchecked")]))
        self.assertEqual(design_static.report(timed, measured=(8, 300)),
                         (True, [said(PYTHON, "performance_unchecked")]))
        self.assertEqual(printed(design_static), (2, [said(PYTHON, "usage", design_static.SCRIPT)]))
        self.assertEqual(printed(design_static, timed)[1][-1],
                         said(PYTHON, "closing, test_designer.feedback.static.closing.unsaid"))

    def test_the_lines_of_the_program_for_vitest_files(self):
        self.assertEqual(design_static_es.report(self.write("notes.py", "")),
                         (False, [said(VITEST, "vitest.invalid_path", ".test.ts", ".test.ts")]))
        # In a design of Jest files the line names a Jest file's ending: told a vitest file's, as it was, the
        # designer of Jest files read that each of its files had to be named <name>.test.ts.
        self.assertEqual(design_static_es.report(self.write("table.test.ts", ""), pattern=r"[a-z0-9_]+\.test\.js", ending=".test.js"),
                         (False, [said(VITEST, "vitest.invalid_path", ".test.js", ".test.js")]))
        alias = self.write("alias.test.ts", 'import { expect, test } from "vitest";\nimport { _reset } from "#state";\n\n'
                           'test("resets", () => {\n  expect(_reset()).toBe(1);\n});\n')
        self.assertEqual(design_static_es.report(alias, listed=set()), (False, [
            "private_name: names: _reset",
            said(VITEST, "vitest.undecided", "'#state'")]))
        self.assertEqual(printed(design_static_es), (2, [said(VITEST, "usage", design_static_es.SCRIPT)]))
        self.assertEqual(printed(design_static_es, alias)[1][-1],
                         said(VITEST, "closing, test_designer.feedback.static.vitest.closing.unsaid"))

    def test_the_designer_s_prompt_names_the_forbidden_calls_as_before_and_reads_them_from_the_catalog(self):
        prompts_read = (leaf_test_design._designer_prompt(45), leaf_test_design._designer_prompt(45, kind="node"))
        for prompt, program, entry in zip(prompts_read, (PYTHON, VITEST),
                                          ("test_designer.forbidden_calls", "test_designer.vitest.forbidden_calls")):
            self.assertIn(", calls " + TEXTS[program][entry] + ", or uses a name starting with an underscore", prompt, entry)
        # The slot is filled with the catalog's copy: the constant of a program is not what the prompt reads.
        with patch.object(leaf_test_design, "FORBIDDEN_CALLS_TEXT", "nothing"), \
                patch.object(design_static_es, "FORBIDDEN_CALLS_TEXT", "nothing"):
            self.assertEqual((leaf_test_design._designer_prompt(45), leaf_test_design._designer_prompt(45, kind="node")),
                             prompts_read)


if __name__ == "__main__":
    unittest.main()
