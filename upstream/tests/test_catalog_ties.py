# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the catalog says in words that a constant or the table of ecosystems decides.

A rule that stands twice, once as a number or a pattern the code applies and once as a sentence an
agent reads, drifts: the code is changed and the sentence still says the old rule. Two kinds are
held together here.

- A bound that a prompt names is a slot the code fills from the constant the gate applies, so the
  sentence cannot say another number. (Before, the scenario text said "more than a hundred" and
  "eight" beside MAX_SCENARIO_FUNCTIONS and MAX_TESTS, and the designer's prompt "at most 8" beside
  MAX_DESIGNED_GPUS.)
- ecosystems.json decides which files of a Node project are the verifier's, which of them an author
  is lent, and how a designed test file is named; the sentences that say so stay prose. Each
  pattern of the data is laid here to the words of the entry that cover it: a pattern that is
  added without words for it, and words whose pattern is gone, fail.

And three sentences that a rule of the code made untrue when it changed (which resource files a call
is lent, where designed tests stand, why a capture drops designed files) are held to that rule.
"""

import ast
import fnmatch
import inspect
import re
import unittest
from unittest.mock import patch

from nanolize import design_static, ecosystems, leaf_test_design, performance, prompts


class BoundsFilledFromTheirConstants(unittest.TestCase):
    def designer(self, **conditions):
        return leaf_test_design._designer_prompt(60, **conditions)

    def test_the_prompts_name_the_numbers_the_gates_apply(self):
        timed = performance.normalize(True)
        scenarios = self.designer(scenarios=True)
        self.assertIn("defines no scenario function, more than %d of them or a test" % design_static.MAX_SCENARIO_FUNCTIONS,
                      scenarios)
        self.assertIn("Test files and scenario files together are at most %d in one answer." % leaf_test_design.MAX_TESTS,
                      scenarios)
        for prompt in (self.designer(performance=timed), self.designer(performance=timed, declared=True)):
            self.assertIn("beside the %d test and scenario files" % leaf_test_design.MAX_TESTS, prompt)
        for kind in (ecosystems.PYTHON, ecosystems.NODE):  # both read the same sentence on GPUs
            self.assertIn("(1 unless the behavior needs more, at most %d, and at most test_environment's gpus"
                          % leaf_test_design.MAX_DESIGNED_GPUS, self.designer(kind=kind))
        # The numbers are the ones the harness holds an answer and a file to.
        self.assertEqual(leaf_test_design.DESIGN_SCHEMA["properties"]["tests"]["maxItems"], leaf_test_design.MAX_TESTS)
        self.assertEqual(leaf_test_design.MAX_SCENARIOS, leaf_test_design.MAX_TESTS)
        many = "".join("def scenario_case_%d():\n    return %d\n" % (index, index)
                       for index in range(design_static.MAX_SCENARIO_FUNCTIONS + 1))
        self.assertIn("too_many_scenario_functions", design_static.scenario_reasons(many))
        self.assertNotIn("too_many_scenario_functions", design_static.scenario_reasons(many.rsplit("def ", 1)[0]))
        self.assertTrue(leaf_test_design._gpu_reasons({"gpus": leaf_test_design.MAX_DESIGNED_GPUS + 1}, True))
        self.assertFalse(leaf_test_design._gpu_reasons({"gpus": leaf_test_design.MAX_DESIGNED_GPUS}, True))

    def test_the_design_applies_the_constants_where_it_gives_the_codes(self):
        # Two of the bounds are applied inside the design itself, which cannot be run for one answer: the room of
        # an answer for scenario files, where too_many_files is given, and the most GPUs a file may ask for,
        # which the design hands to the gate. Its source is read for them: a bound written there as another
        # number, beside a sentence that names the constant, fails here.
        design = next(node for node in ast.parse(inspect.getsource(leaf_test_design)).body
                      if isinstance(node, ast.FunctionDef) and node.name == "design_tests")

        def assigned(name):
            return [ast.unparse(node.value) for node in ast.walk(design) if isinstance(node, ast.Assign)
                    and [ast.unparse(target) for target in node.targets] == [name]]
        self.assertEqual(assigned("room"), ["MAX_TESTS - len(answer['tests']) if proposed else 0"])
        loops = [node for node in ast.walk(design) if isinstance(node, ast.For)
                 and re.search(r"\bTOO_MANY\)", "".join(ast.unparse(item) for item in node.body))]
        refused = [ast.unparse(loop.iter) for loop in loops  # the loop that gives the code, not the ones around it
                   if not any(other is not loop and other in list(ast.walk(loop)) for other in loops)]
        self.assertEqual(refused, ["proposed[max(0, room):]"])  # the files beyond that room, and no others
        self.assertEqual(assigned("gpu_limit")[0], "min(MAX_DESIGNED_GPUS, gpu) if counted else MAX_DESIGNED_GPUS")
        self.assertTrue(all(limit.startswith("min(gpu_limit, ") for limit in assigned("gpu_limit")[1:]))  # only ever less
        given = [ast.unparse(node) for node in ast.walk(design) if isinstance(node, ast.Call)
                 and ast.unparse(node.func) == "_gpu_reasons"]
        self.assertTrue(given)
        self.assertTrue(all(call.endswith(", gpu_limit)") for call in given), given)
        self.assertEqual(leaf_test_design.TOLD.TOO_MANY[0], "too_many_files")

    def test_a_changed_constant_changes_the_sentence(self):
        timed = performance.normalize(True)
        with patch.object(leaf_test_design, "MAX_TESTS", 5), patch.object(design_static, "MAX_SCENARIO_FUNCTIONS", 7), \
                patch.object(leaf_test_design, "MAX_DESIGNED_GPUS", 3):
            scenarios = self.designer(scenarios=True)
            self.assertIn("more than 7 of them or a test", scenarios)
            self.assertIn("together are at most 5 in one answer", scenarios)
            self.assertIn("at most 3, and at most test_environment's gpus", scenarios)
            self.assertIn("beside the 5 test and scenario files", self.designer(performance=timed))
            self.assertIn("beside the 5 test and scenario files", self.designer(performance=timed, declared=True))

    def test_the_entries_hold_no_such_number_in_words(self):
        entries = prompts.entries()
        for key, slots in (("test_designer.prompt", {"max_gpus"}), ("test_designer.scenarios", {"max_scenario_functions", "max_tests"}),
                           ("test_designer.performance", {"max_tests"}), ("test_designer.performance.declared", {"max_tests"})):
            self.assertLessEqual(slots, set(entries[key]["slots"]), key)
            self.assertIsNone(re.search(r"\b(?:eight|a hundred|at most 8,)", entries[key]["text"]), key)


# The patterns of the Node entry's verifier_files, each with the words of author.verifier_files.node that
# cover it. A pattern the entry names stands for itself; the others are named by their kind.
EVERY_KIND = "the files its package manager, compiler and test runner read are the verifier's too, wherever they lie"
LOCK, MANAGER = "the lock file", "the package manager's settings"
RUNNER = "the test runner's configuration (vitest.config.*, jest.config.*)"
VERIFIER_WORDS = {
    "package.json": "package.json",
    "package-lock.json": LOCK, "npm-shrinkwrap.json": LOCK, "yarn.lock": LOCK, "pnpm-lock.yaml": LOCK, "bun.lock": LOCK,
    "bun.lockb": LOCK,
    "pnpm-workspace.yaml": MANAGER, ".npmrc": MANAGER, ".yarnrc": MANAGER, ".yarnrc.yml": MANAGER,
    "tsconfig*.json": "tsconfig.json and tsconfig.*.json",
    "vite.config.*": RUNNER, "vitest.config.*": RUNNER, "vitest.workspace.*": RUNNER, "jest.config.*": RUNNER,
    ".mocharc.*": RUNNER,
    # A compiler's and an editor's own settings: the entry names them by kind alone.
    "jsconfig*.json": EVERY_KIND, "babel.config.*": EVERY_KIND, ".babelrc": EVERY_KIND, ".babelrc.*": EVERY_KIND,
    ".env": ".env and .env.*", ".env.*": ".env and .env.*", "postcss.config.*": "postcss.config.*", ".swcrc": ".swcrc",
}
# The names that entry writes out, each with a file that is so named: every one is the verifier's by the data.
NAMED_FILES = {"package.json": "package.json", "tsconfig.json": "tsconfig.json", "tsconfig.*.json": "tsconfig.build.json",
               "vitest.config.*": "vitest.config.ts", "jest.config.*": "jest.config.js", ".env": ".env",
               ".env.*": ".env.local", "postcss.config.*": "postcss.config.js", ".swcrc": ".swcrc"}
# The files an author is lent, with the words of the two entries that say so.
LENT_WORDS = {"package.json": "package.json", "tsconfig*.json": "tsconfig files",
              "jsconfig*.json": "the module type, the entry points, the compiler's options and the dependencies they name"}


class TheTableOfEcosystemsAndItsSentences(unittest.TestCase):
    def test_every_file_that_is_the_verifiers_in_a_node_project_has_its_words(self):
        node = ecosystems.get(ecosystems.NODE)
        text = prompts.text("author.verifier_files.node")
        self.assertEqual(set(VERIFIER_WORDS), set(node.verifier_files))
        for pattern, words in VERIFIER_WORDS.items():
            self.assertIn(words, text, pattern)
        self.assertEqual({pattern for pattern, words in VERIFIER_WORDS.items() if words == LOCK}, set(node.lock_files))
        for written, name in NAMED_FILES.items():
            self.assertIn(written, text)
            self.assertEqual(ecosystems.verifier_owner(name), ecosystems.NODE, name)

    def test_what_an_author_of_a_node_project_is_lent_has_its_words(self):
        node = ecosystems.get(ecosystems.NODE)
        self.assertEqual(set(LENT_WORDS), set(node.lent_files))
        told = prompts.text("author.verifier_files.node")
        self.assertIn("You are lent the project's package.json and its tsconfig files to read", told)
        for pattern, words in LENT_WORDS.items():
            self.assertIn(words, told, pattern)
        reference = prompts.text("author.source_reference.build_configuration")
        self.assertIn("for a Node project its package.json and its tsconfig files", reference)
        for name in ("package.json", "tsconfig.json", "jsconfig.json"):
            self.assertTrue(ecosystems.lent_to_authors(name), name)
        self.assertFalse(ecosystems.lent_to_authors("package-lock.json"))  # never a lock file: the entry names none

    def test_a_designed_file_is_named_as_its_designer_is_told(self):
        # The sentence gives the form of the name and the letters it may have; the pattern of the data takes
        # exactly the names of that form.
        vitest, jest = ecosystems.forms(ecosystems.NODE)
        for kind, designed, key, form in (
                (ecosystems.PYTHON, ecosystems.get(ecosystems.PYTHON).designed_test, "test_designer.prompt",
                 "named test_<name>.py with lowercase letters, digits and underscores"),
                (ecosystems.NODE, vitest, "test_designer.vitest", "A file is named <name>.test.ts in the payload's "
                 "directory, with lowercase letters, digits and underscores before .test.ts"),
                # The other form of a Node project's designed test, in the entry its own designer reads.
                (ecosystems.NODE, jest, "test_designer.jest", "A file is named <name>.test.js in the payload's "
                 "directory, with lowercase letters, digits and underscores before .test.js")):
            self.assertEqual(key == "test_designer.prompt" or key == "test_designer." + designed["runner"], True, key)
            named = designed["name"].replace("{stem}", "<name>")
            self.assertIn(named, form)
            self.assertIn(form, prompts.entries()[key]["text"], kind)
            for stem, fits in (("adds_two", True), ("a", True), ("case_2", True), ("Adds", False), ("adds-two", False),
                               ("adds.two", False), ("adds two", False), ("", False), ("ädds", False)):
                name = designed["name"].replace("{stem}", stem)
                self.assertEqual(re.fullmatch(designed["pattern"], name) is not None, fits, name)
                self.assertEqual(re.fullmatch(leaf_test_design._test_file(kind, designed), name) is not None, fits, name)
                if designed is ecosystems.get(kind).designed_test:
                    self.assertEqual(ecosystems.get(kind).designed_name(name), fits, name)
        # A design of vitest files refuses the other ecosystem's name, as its designer is told; one of Jest
        # files also the name of the ecosystem's other runner.
        self.assertIn("one named test_<name>.py is refused here", prompts.text("test_designer.vitest"))
        self.assertIn("one named test_<name>.py or <name>.test.ts is refused here", prompts.text("test_designer.jest"))
        self.assertFalse(ecosystems.get(ecosystems.NODE).designed_name("test_adds_two.py"))
        for name in ("test_adds_two.py", "adds_two.test.ts"):
            self.assertIsNone(re.fullmatch(leaf_test_design._test_file(ecosystems.NODE, jest), name), name)

    def test_what_is_named_as_packaging_to_a_node_design_is_the_verifiers_in_every_candidate(self):
        # The sentence gives the reason a test of such a file shows nothing: the file is the verifier's. So
        # every file it names is one the data gives the verifier, for either runner and for Jest's alone.
        node = ecosystems.get(ecosystems.NODE)
        owned = lambda name: any(fnmatch.fnmatchcase(name, pattern) for pattern in node.verifier_files)
        both, jest = prompts.text("shared.test_grounds.node"), prompts.text("shared.test_grounds.jest")
        vitest = prompts.text("shared.test_grounds.vitest")
        self.assertIn("Packaging is here what package.json states, the lock file and tsconfig.json: these files are the "
                      "verifier's in every candidate", both)
        self.assertIn("Packaging is for these files also Jest's own configuration (jest.config.*, the jest key of "
                      "package.json) and the settings of the transform that compiles them (babel.config.*, .babelrc): "
                      "those files are the verifier's in every candidate as well.", jest)
        for name in ("package.json", "tsconfig.json", *node.lock_files, "jest.config.js", "jest.config.ts", "jest.config.cjs",
                     "babel.config.js", "babel.config.json", ".babelrc"):
            self.assertTrue(owned(name), name)
        for pattern in ("jest.config.*", "babel.config.*", ".babelrc"):
            self.assertIn(pattern, node.verifier_files)
        # The same extent for vitest's sides: its own configuration is the verifier's as Jest's is.
        self.assertIn("Packaging is for these files also vitest's own configuration (vitest.config.*, vite.config.*, "
                      "vitest.workspace.*): those files are the verifier's in every candidate as well.", vitest)
        for pattern in ("vitest.config.*", "vite.config.*", "vitest.workspace.*"):
            self.assertIn(pattern, node.verifier_files)
        for name in ("vitest.config.ts", "vite.config.js", "vitest.workspace.ts"):
            self.assertTrue(owned(name), name)
        self.assertFalse(owned("src/index.ts"))

    def test_the_fake_timers_named_to_each_runners_sides_pass_the_rules_before_a_run(self):
        # The one rule (fake timers are allowed) is told to the two runners' sides to the same extent: the calls
        # that set the clock and the calls that advance it, each of which the gate lets pass in that runner's file.
        from nanolize import design_static_es
        for runner, name, head in (
                ("vitest", "adds.test.ts", 'import { expect, test, vi } from "vitest";\n'),
                ("jest", "adds.test.js", "")):
            told = prompts.text("shared.test_grounds." + runner)
            told = told[told.index("The fake timers are"):]
            told = told[:told.index(").") + 2]  # the one sentence that names them
            calls = re.findall(r"\b(?:vi|jest)\.[A-Za-z]+", told)
            object_ = "vi" if runner == "vitest" else "jest"
            self.assertEqual(calls, [object_ + "." + call for call in ("useFakeTimers", "setSystemTime", "advanceTimersByTime",
                                                                       "runAllTimers")], runner)
            for call in calls:
                text = head + call + "();\ntest(\"a\", () => { expect(1).toBe(1); });\n"
                self.assertEqual(design_static_es.static_reasons(text, frozenset(), name), [], call)

    def test_what_a_mark_makes_of_a_test_is_said_to_both_sides_as_the_gate_reads_it(self):
        # The gate asks for one test that is sure to run, so a file with one plain test and several marked ones
        # reaches a reviewer, who is told that the values the tests assert passed on the original. A test that did
        # not run, or that passes when its body fails, shows no such thing: both sides of a Node design read
        # what each mark makes of a test, and every mark the gate reads is named.
        from nanolize import design_static_es
        told = prompts.text("shared.test_grounds.node")
        marks = ("A test marked skip or todo does not run, one marked skipIf or runIf runs by a condition only a run knows, and "
                 "one marked fails, or failing, passes when its body fails; a mark on a describe holds for every test in it, "
                 "and a test in a suite written xdescribe does not run.")
        self.assertEqual(told.count(marks), 1)
        # ... and the mark that keeps the unmarked tests from running. The gate holds a test marked only for one
        # that is sure to run and still counts the tests beside it as cases of the file; they do not run.
        only = ("A test marked only, also one written fit or in a suite marked only or written fdescribe, keeps every test "
                "of its file that is not so marked from running.")
        self.assertEqual(told.count(only), 1)
        self.assertIn("fit", design_static_es.TESTS)
        self.assertIn("fdescribe", design_static_es.SUITES)
        self.assertEqual(told.count("A test that does not run, or that passes when its body fails, shows nothing of its leaf: "
                                    "a file stands on the tests that run."), 1)
        beside = ('const { add } = require("../../../src/calc");\ntest.only("a", () => { expect(add(1, 2)).toBe(3); });\n'
                  'test("plain", () => { expect(add(2, 2)).toBe(4); });\n')
        self.assertEqual(design_static_es.static_reasons(beside, frozenset(), "adds.test.js"), [])
        self.assertEqual(design_static_es.test_names(beside, "adds.test.js"), ["a", "plain"])
        for mark in (*design_static_es.NOT_RUN, *design_static_es.NOT_SURE, *design_static_es.SKIPPED_SUITES):
            self.assertRegex(marks, r"\b%s\b" % mark)
        self.assertEqual(sorted((*design_static_es.NOT_RUN, *design_static_es.NOT_SURE, *design_static_es.SKIPPED_SUITES)),
                         sorted(["skip", "todo", "skipIf", "runIf", "fails", "failing", "xdescribe"]))
        for runner in leaf_test_design.designed_runners(ecosystems.NODE):
            for prompt in (leaf_test_design._designer_prompt(60, kind=ecosystems.NODE, runner=runner),
                           leaf_test_design._reviewer_prompt(kind=ecosystems.NODE, runner=runner)):
                self.assertEqual(prompt.count(marks), 1, runner)
        self.assertNotIn("xdescribe", leaf_test_design._reviewer_prompt())  # nothing of it for a design of pytest files
        # The gate reads each mark so: a file whose only test carries it has no test that is sure to run.
        head = 'const { add } = require("../../../src/calc");\n'
        case = '("a", () => { expect(add(1, 2)).toBe(3); });\n'
        for only in ("test.skip" + case, "test.skipIf(true)" + case, "test.runIf(true)" + case, "test.fails" + case,
                     "test.failing" + case, 'test.todo("a");\nexpect(1);\n', 'describe.skip("s", () => { test' + case + "});\n",
                     'describe.runIf(true)("s", () => { test' + case + "});\n", 'xdescribe("s", () => { test' + case + "});\n"):
            with self.subTest(only=only[:24]):
                self.assertIn("no_test_function", design_static_es.static_reasons(head + only, frozenset(), "adds.test.js"))
                self.assertNotIn("no_test_function",
                                 design_static_es.static_reasons(head + only + "test" + case, frozenset(), "adds.test.js"))

    def test_the_directories_an_install_leaves_are_named_to_both_sides_of_a_node_design(self):
        told = prompts.text("shared.test_grounds.node")
        for directory in ecosystems.get(ecosystems.NODE).dependency_directories:
            self.assertIn("dependency_directories, which is what an install left beside the source (" + directory + ")", told)
        self.assertEqual(len(ecosystems.get(ecosystems.NODE).dependency_directories), 1)

    def test_the_pytest_settings_that_are_the_verifiers_are_named_to_an_author(self):
        python = ecosystems.get(ecosystems.PYTHON)
        told = next(paragraph for paragraph in prompts.text("author.contract.instructions").split("\n\n")
                    if paragraph.startswith("Ignore rules and pytest settings are verifier-owned"))
        for name in (*python.verifier_files, *python.verifier_sections):
            self.assertIn(name, told)
        # Every section of pytest's the data names is one of the three forms the sentence gives.
        forms = ("pytest", "tool:pytest", "tool.pytest.*")
        for form in forms:
            self.assertIn("[" + form + "]", told)
        for file, sections in python.verifier_sections.items():
            for section in sections:
                if "pytest" in section:
                    self.assertTrue(any(fnmatch.fnmatchcase("tool." + section if file == "pyproject.toml" else section, form)
                                        or section == form for form in forms), (file, section))


class SentencesHeldToARuleThatChanged(unittest.TestCase):
    def test_which_resource_files_a_call_is_lent_is_said_as_the_lending_rule_holds_it(self):
        # A call was lent the resource files beside every capability it was lent source of. Now only those beside
        # source that an author writes: beside capabilities kept whole alone a file is the original's as their
        # code is, and no call of any kind is lent it. The sentence every author's contract holds said the first.
        from nanolize import scope_baseline, source_reference
        said = prompts.text("shared.limitation.fresh_repository")
        self.assertIn("the original's source and resource files of the capabilities it works on, of those they depend on "
                      "and of the ones above them, a resource file only where it lies beside source that an author writes "
                      "(one that lies beside capabilities the job keeps whole as the original's alone is lent to no call)", said)
        near = {"pkg/core.json": {"core"}, "lib/table.json": {"whole"}, "mixed/both.json": {"core", "whole"}}
        with patch.object(source_reference, "beside", lambda plan: near), \
                patch.object(scope_baseline, "kept_whole", lambda plan: {"whole"}):
            everything = ["core", "whole"]  # a call's capabilities with those they depend on and the ones above them
            self.assertEqual(source_reference.written({}, everything), ["core"])
            self.assertEqual(source_reference.resources({}, source_reference.written({}, everything)),
                             ["pkg/core.json", "mixed/both.json"])
            self.assertEqual(source_reference.resources({}, everything), list(near))  # what the place alone gave
        # And that is what the listing of a call asks: the resource files beside those an author writes.
        self.assertIn("resources(plan, written(plan, everything))", inspect.getsource(source_reference.listing))

    def test_where_designed_tests_stand_is_said_to_an_examiner_as_a_design_places_them(self):
        # A design puts a leaf's files into a directory of the designed tests' name beside the project's own tests
        # or source where the project's test runner collects no file of the usual one. The examiner of a study was
        # told of the usual directory alone, so a placed design's files read as files of the project.
        import tempfile
        from pathlib import Path
        from nanolize import leaf_assignment
        said = prompts.text("examiner.prompt")
        self.assertIn("everything under " + leaf_assignment.DESIGNED_TESTS + " and, in a project whose test runner collects "
                      "no file there, under a directory " + leaf_assignment.DESIGNED_DIRECTORY + "/ beside its own tests or "
                      "source files (designed tests and scenario files, which only give inputs)", said)
        with tempfile.TemporaryDirectory() as temporary:
            tree = Path(temporary)
            for name in ("src/domain/a.ts", "spec/unit/a.spec.ts"):
                (tree / name).parent.mkdir(parents=True)
                (tree / name).write_text("")
            check = {"name": "own", "capabilities": ["leaf"],
                     "argv": ["node", "node_modules/vitest/vitest.mjs", "run", "spec/unit/a.spec.ts"]}
            plan = {"checks": {"retained": [check]}, "capabilities": [{"id": "leaf", "files": ["src/domain/a.ts"]}],
                    "manifest": {"checks": []}}
            places = leaf_test_design.places(plan, "leaf", tree, ecosystems.NODE)
        # Beside the leaf's own tests, then beside its source: each a directory of that one name.
        self.assertEqual(places, ["spec/unit/" + leaf_assignment.DESIGNED_DIRECTORY + "/",
                                  "src/domain/" + leaf_assignment.DESIGNED_DIRECTORY + "/"])
        for place in places:
            self.assertEqual(leaf_assignment.designed_place(place + "leaf/a.test.ts"), place)
        self.assertEqual(leaf_assignment.DESIGNED_TESTS, "tests/" + leaf_assignment.DESIGNED_DIRECTORY + "/")

    def test_why_a_capture_drops_designed_files_is_said_to_a_controller_with_both_causes(self):
        # The capture after a design drops designed files for two causes: the original changed under it (all of
        # them), and a check of the project that passed before them fails with them (those of the leaves the
        # check names, with one more capture for the rest, or all). The tool's summary named the first alone, and
        # not that designed tests can stay.
        from nanolize import execution, job_tools
        from nanolize.job_tools import freeze
        said = job_tools.TOOLS["capture_baseline"].summary
        for words in ("designed files are dropped (designed_tests_dropped: how many tests and performance files went, and "
                      "kept, how many designed tests stay)",
                      "When the original changed under the capture, all of those designs go and the result is the baseline "
                      "of the plan before them.",
                      "When a check of the project that passed before the designed files fails with them, the designed "
                      "files of the leaves whose files that check's output names go, and the baseline is captured once "
                      "more with the others; all of them go where a failing check's output names none, where the design "
                      "also committed performance files, or where a check still fails then."):
            self.assertIn(words, said)
        # Each cause for which all of them go, as the code gives them (the alternatives of _drop_breaking's
        # ``cause``), with the words of the summary that say it. A cause that is added there has no words here,
        # and the test fails until the summary says it. (The last is no cause of its own to a reader: where the
        # output names files of every leaf, the files of the leaves it names are all of them.)
        said_as = {"a check still fails without the files that were named": "or where a check still fails then",
                   "what the failing checks said names none of the designed files": "where a failing check's output names none",
                   "one of the failing checks names none of the designed files": "where a failing check's output names none",
                   "the design also committed performance files, which go with its commit":
                       "where the design also committed performance files",
                   "what the failing checks said names files of every leaf of the design":
                       "the designed files of the leaves whose files that check's output names go"}
        chosen = next(node.value for node in ast.walk(ast.parse(inspect.getsource(execution._drop_breaking).lstrip()))
                      if isinstance(node, ast.Assign) and [getattr(target, "id", None) for target in node.targets] == ["cause"])
        causes = []
        while isinstance(chosen, ast.IfExp):
            causes.append(chosen.body.value)
            chosen = chosen.orelse
        self.assertEqual((sorted(causes), chosen.value), (sorted(said_as), None))
        for cause, words in said_as.items():
            self.assertIn(words, said, cause)
        self.assertNotIn("regardless. The After", said)
        # What the two droppers return is what the summary names, and the capture hands it on under that key.
        returned = {function: [sorted(key.value for key in node.value.elts[1].keys)
                               for node in ast.walk(ast.parse(inspect.getsource(function).lstrip()))
                               if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple)
                               and isinstance(node.value.elts[1], ast.Dict)]
                    for function in (execution._drop_breaking, execution._drop_designs)}
        self.assertEqual(returned[execution._drop_breaking], [["kept", "performance", "tests"]])
        self.assertEqual(set(map(tuple, returned[execution._drop_designs])), {("performance", "tests")})
        capture = inspect.getsource(freeze._capture_designed)
        for call in ("ex._designs_break(job_dir, result[\"baseline\"])", "ex._drop_breaking(", "ex._drop_designs(",
                     "whole=partly is not None"):
            self.assertIn(call, capture)
        self.assertIn('**({"designed_tests_dropped": dropped} if dropped else {})', inspect.getsource(freeze))

    def test_what_a_designer_does_with_an_original_test_follows_the_reason_the_conversion_wrote(self):
        # A designer is given each original test the conversion marked migrate with the conversion's reason, and
        # was told to sort them by one criterion: "Where the reason names no private name (the test uses the
        # public interface already and could only not be taken over by itself), take it over as it stands". The
        # conversion also writes reasons without a private name for tests that cannot be taken over: one that
        # reads a file other tools run or obey, which no rewritten project holds (a copy fails there whatever
        # the leaf does), and one that reads no name of the contract, which nothing shows to test the leaf. The
        # sorting now follows what the reason says, in the conversion's words.
        from nanolize import recovered_tests
        told = prompts.text("test_designer.migration")
        self.assertNotIn("names no private name", told)
        # The reasons of a test that uses the public interface already, each with the words of the rule that
        # takes it over as it stands.
        source = inspect.getsource(recovered_tests)
        for words in ("could not be read apart", "a program other than pytest", "stayed coupled when written together"):
            self.assertIn(words, source)
            self.assertIn(words, told)
        self.assertIn("a program other than pytest", recovered_tests.NO_COMMAND)
        # The two reasons without a name of the project for a test that is not copied, each with its rule.
        self.assertIn("a file that other tools run or obey", recovered_tests._FORMS["tool_file"])
        self.assertIn("Where the reason is that the test reads a file that other tools run or obey (a workflow under "
                      ".github, an editor's or an agent's settings), do not copy the test", told)
        self.assertIn("reads no name of the project's contract", recovered_tests.NO_EVIDENCE)
        self.assertIn("Where the reason is that the test reads no name of the project's contract, nothing shows that it "
                      "tests this leaf", told)
        # The forms of a reason whose name is none of the project's. One that is added has no rule until the
        # entry says what a designer does with such a test. (The two of a test file's own name hold in that file
        # alone: such a test is written anew, like one with a name beyond the contract.)
        self.assertEqual(recovered_tests._NOT_NAMES, {"own_file", "own_path", "tool_file"})
        # Such a test is left out where nothing of it is behavior of the project, and both sides read that the
        # exclusion is accepted: the designer in the rule on excluded, its reviewer before the verdicts.
        files = "about a file of the repository that is no part of what the project does"
        review = prompts.text("test_reviewer.exclusions")
        self.assertIn("packaging) counts as one about internal state, and so does one " + files, told)
        self.assertIn("neither is behavior of the leaf, no file is held to either", told)
        # ... the reviewer beside packaging, so that the verdict follows the rule it is the verdict of.
        self.assertIn("an assertion about it counts as one about internal state. So does an assertion " + files, review)
        self.assertIn("none about behavior a user can observe through the public interface. Accept such an exclusion.",
                      review)
        # So does the reviewer of the file that stands for such a test: it is told to veto a file that leaves out
        # an assertion of the original or no longer gives its input, and the file its designer is told to write
        # does both.
        of_files = prompts.text("test_reviewer.migration")
        self.assertIn("is no reason for a veto. Nor is one " + files, of_files)
        self.assertIn("or the reading of such a file", of_files)
        for example in ("a file that other tools run or obey", "the text of a license", "which files the repository holds"):
            self.assertIn(example, told)
            self.assertIn(example, review)
            self.assertIn(example, of_files)
        # As the sessions read it: only the designer of a leaf with tests to migrate, and every reviewer of exclusions.
        self.assertIn("do not copy the test", leaf_test_design._designer_prompt(60, graph=True, migration=True))
        self.assertNotIn("do not copy the test", leaf_test_design._designer_prompt(60, graph=True))
        self.assertIn("Nor is one " + files, leaf_test_design._reviewer_prompt(migration=True))
        self.assertNotIn("Nor is one " + files, leaf_test_design._reviewer_prompt())
        self.assertIn("So does an assertion " + files, leaf_test_design._exclusion_reviewer_prompt(True))
        # The rules stand in the order a designer reads a reason by: the two kinds of test that are not copied,
        # then the reasons of one that is taken over as it stands, then "Otherwise" for every other reason.
        places = [told.index(words) for words in (
            "do not copy the test", "nothing shows that it tests this leaf: where what it asserts is no behavior",
            "stayed coupled when written together, take it over as it stands, with what it needs of its file. "
            "Otherwise write a test")]
        self.assertEqual(places, sorted(places))
        # Each of the two kinds says what to do with a test that checks nothing of the leaf, where its reason is
        # read: the ordinary test without a name of the contract (one on the text of a license) does not reach the
        # leaf at all, and "Otherwise" is not its rule.
        self.assertIn("so write what the test checks of the leaf without that file, and where it checks nothing of the "
                      "leaf, list it in excluded with that reason.", told)
        self.assertIn("nothing shows that it tests this leaf: where what it asserts is no behavior of the project (the "
                      "text of a license, which files the repository holds), list it in excluded with that reason, and "
                      "where you find that it does reach the leaf, take it over in a file of its own.", told)


class TheSentenceOfAWorkloadAndItsReaders(unittest.TestCase):
    """shared.test_performance.sentence tells the designer and the reviewer of a benchmark file of another
    language than Python where the comment that holds a workload's sentence stands and what a claim line in
    it does. Each of its statements is held here to the reader of that language and to the gate: before,
    the reviewer was told one place, the designer another, and the reader of a C++ file took a third."""

    def read(self, language, content):
        from nanolize import benchmark_generators
        return [(name, sentence, claim) for name, sentence, _, claim in benchmark_generators.of(language).benchmarks(
            {"content": content, "language": language, "path": "tests/nanolize_contracts/leaf/bench_a.timed.ts"})]

    def test_the_entry_names_the_bound_the_gate_applies_and_what_the_gate_refuses_in_a_sentence(self):
        said = prompts.render("shared.test_performance.sentence", max_description=str(leaf_test_design.MAX_MEASURED_DESCRIPTION))
        self.assertIn("one sentence of at most %d characters" % leaf_test_design.MAX_MEASURED_DESCRIPTION, said)
        self.assertNotIn("${", said)
        self.assertIn("names no test, no file and no code, and has no :: in it", said)
        refused = leaf_test_design._sentence_reasons
        self.assertEqual((refused("Sorts a std::vector of a thousand numbers.", set()), refused("Runs bench_a twice.", {"bench_a"})),
                         (["the sentence names a test"],) * 2)
        # A claim that a sentence names is refused by nothing: the entry does not say that it is.
        self.assertEqual(refused("Measures claim-1 with a thousand rows.", set()), [])
        self.assertEqual(re.findall(r"The sentence names [^.]*\.", said),
                         ["The sentence names no test, no file and no code, and has no :: in it."])
        # The bound is counted with white space joined, and a claim line is not counted (sentence 9).
        long = "x" * leaf_test_design.MAX_MEASURED_DESCRIPTION
        for sentence, silent in ((long, []), (long + "y", ["bench_a"]), (long[:-1] + "  \n y", ["bench_a"])):
            self.assertEqual(design_static.description_reasons([("bench_a", sentence, None, None)],
                                                               leaf_test_design.MAX_MEASURED_DESCRIPTION)[1], silent)
        head = '#include "nanolize.h"\n'
        self.assertEqual(self.read("cpp", head + "// claim: claim-1\n// " + long + "\nNANOLIZE_BENCH(a) { }\n"),
                         [("bench_a", long, "claim-1")])

    def test_the_comment_stands_where_the_entry_says_for_each_language(self):
        said = prompts.render("shared.test_performance.sentence", max_description="300")
        head = '#include "nanolize.h"\n'
        # Sentences 4 and 5: // lines directly above NANOLIZE_BENCH, else above NANOLIZE_SETUP of the same name.
        self.assertIn("above NANOLIZE_BENCH(name), or above NANOLIZE_SETUP(name) of the same name where no comment stands "
                      "above NANOLIZE_BENCH(name)", said)
        for content, sentence in ((head + "// Adds.\nNANOLIZE_BENCH(a) { }\n", "Adds."),
                                  (head + "// Adds.\nNANOLIZE_SETUP(a) { return 0; }\nNANOLIZE_BENCH(a) { }\n", "Adds."),
                                  (head + "// Builds.\nNANOLIZE_SETUP(a) { return 0; }\n// Adds.\nNANOLIZE_BENCH(a) { }\n", "Adds."),
                                  (head + "// Adds.\n\nNANOLIZE_BENCH(a) { }\n", ""),
                                  (head + "/* Adds. */\nNANOLIZE_BENCH(a) { }\n", "")):
            self.assertEqual(self.read("cpp", content), [("bench_a", sentence, None)], content)
        # Sentence 6: above the line of nanolize.Bench; a //go: line between the comment and that line leaves the
        # workload without a sentence, one above the comment does not, and after one the comment begins anew.
        self.assertIn("In a Go file it stands above the line of nanolize.Bench, and a //go: line between the comment and "
                      "that line leaves the workload without a sentence.", said)
        go = '//go:build nanolize\npackage x\nimport "nanolize"\nfunc init() {\n%s\tnanolize.Bench("a", func() {})\n}\n'
        self.assertEqual([self.read("go", go % lines) for lines in (
            "\t// Adds.\n", "\t// Adds.\n\t//go:noinline\n", "\t// Adds.\n\n", "\t//go:noinline\n\t// Adds.\n",
            "\t// Adds.\n\t//go:noinline\n\t// More.\n")],
            [[("bench_a", "Adds.", None)], [("bench_a", "", None)], [("bench_a", "", None)], [("bench_a", "Adds.", None)],
             [("bench_a", "More.", None)]])
        # Sentence 7: above the entry of the list, and of two entries on one line only the first has one.
        self.assertIn("of two entries on one line only the first has one", said)
        rust = "pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {\n    vec![\n        // Adds.\n%s    ]\n}\n"
        self.assertEqual(self.read("rust", rust % '        ("a", Box::new(|| {})), ("b", Box::new(|| {})),\n'),
                         [("bench_a", "Adds.", None), ("bench_b", "", None)])
        # Sentence 8: above the line on which the function itself begins; one block in the place of the // lines.
        # The clause holds for both forms a designer is given: an ES module's export const bench_<name> = and a
        # CommonJS file's exports.bench_<name> =, with the arrow on the same line or on the next.
        self.assertIn("above the line on which the function itself begins (for an arrow function the line of its parameters: "
                      "a comment above a line that ends in = is not read where the arrow stands on the next line)", said)
        for content, sentence in (("// Reads.\nexports.bench_a = () => 1;\n", "Reads."),
                                  ("// Reads.\nexports.bench_a =\n  () => 1;\n", ""),
                                  ("// Reads.\nexports.bench_a =\n  function () { return 1; };\n", "")):
            self.assertEqual(self.read("node", content), [("bench_a", sentence, None)], content)
        self.assertIn("one /* */ block may stand there in the place of the // lines", said)
        for content, sentence in (("// Reads.\nexport function bench_a() { return 1; }\n", "Reads."),
                                  ("/** Reads. */\nexport const bench_a = () => 1;\n", "Reads."),
                                  ("// Reads.\nexport const bench_a =\n  () => 1;\n", ""),
                                  ("// Reads.\nfunction bench_a() { return 1; }\nexport { bench_a };\n", "Reads."),
                                  ("// Reads.\n\nexport function bench_a() { return 1; }\n", "")):
            self.assertEqual(self.read("node", content), [("bench_a", sentence, None)], content)
        self.assertNotIn("vitest", said)
        self.assertNotIn("Jest", said)

    def test_a_claim_line_is_what_the_entry_says_it_is(self):
        said = prompts.render("shared.test_performance.sentence", max_description="300")
        self.assertIn("A line claim: <id> in the same comment is no part of the sentence", said)
        self.assertIn("it names the claim that the workload measures where its designer's answer names no claim for the "
                      "workload, and of several such lines the last counts", said)
        head = '#include "nanolize.h"\n'
        self.assertEqual(self.read("cpp", head + "// claim: one\n// Adds.\n// claim: two\nNANOLIZE_BENCH(a) { }\n"),
                         [("bench_a", "Adds.", "two")])
        # In the same comment: a line above the setup is not read where the benchmark has a comment, and a
        # comment above the benchmark that holds the line alone leaves the workload without a sentence.
        self.assertEqual(self.read("cpp", head + "// claim: one\nNANOLIZE_SETUP(a) { return 0; }\n// Adds.\nNANOLIZE_BENCH(a) { }\n"),
                         [("bench_a", "Adds.", None)])
        self.assertEqual(self.read("cpp", head + "// Adds.\nNANOLIZE_SETUP(a) { return 0; }\n// claim: one\nNANOLIZE_BENCH(a) { }\n"),
                         [("bench_a", "", "one")])
        self.assertEqual(self.read("node", "/**\n * Reads.\n * claim: one\n */\nexport const bench_a = () => 1;\n"),
                         [("bench_a", "Reads.", "one")])
        # Where the answer's entry does not name the workload: the entry's claim comes first.
        test = {"content": head + "// claim: one\n// Adds.\nNANOLIZE_BENCH(a) { }\n", "language": "cpp"}
        self.assertEqual(leaf_test_design._claims_named({**test, "claims": []}), {"bench_a": "one"})
        self.assertEqual(leaf_test_design._claims_named({**test, "claims": [{"function": "bench_a", "claim": "two"}]}),
                         {"bench_a": "two"})
        # (Whatever claim the answer names for the workload: also one the session was not given.)
        self.assertEqual(leaf_test_design._claims_named({**test, "claims": [{"function": "bench_a", "claim": "none-such"}]}),
                         {"bench_a": "none-such"})


class TheNumbersOfABenchmarkFilesRules(unittest.TestCase):
    """Two paragraphs that the designer and the reviewer of a benchmark file both read take a number: the most
    processes and threads a step may have (shared.test_performance.run_limits) and the least by which a
    workload of C or C++ gets slower to be a criterion (shared.test_performance.cpp_margin). Each was written
    out in digits in an entry of each side. The builder gives each paragraph the judge's own number, and the
    share of the memory that the first names in words is the launcher's."""

    def test_each_number_is_the_judges_in_what_both_sides_read(self):
        from nanolize import verification
        limits = verification.limited({"argv": ["true"]})["_limits"]
        most = int(verification.WATCH_SHARE * limits["processes"])
        self.assertIn("tasks=%d," % most, verification._launched(["true"], limits, 0, 3)[6])
        share = {0.9: "nine tenths"}[verification.MEMORY_SHARE]
        least = performance.SLOWED_BUILD_PERCENT
        counted = prompts.render("shared.test_performance.run_limits", max_step_tasks=str(most))
        margin = prompts.render("shared.test_performance.cpp_margin", slowed_build_percent="%g" % least)
        self.assertEqual(counted.count("ends the step when it finds more than %d of them, or finds them holding more than "
                                       "%s of the memory the harness may use" % (most, share)), 1)
        self.assertEqual(margin.count("only where it runs at least %g%% slower with the capability's own source files "
                                      "compiled without optimisation" % least), 1)
        for paragraph in (counted, margin):
            self.assertNotIn("${", paragraph)
        settings = performance.normalize(True)
        for told in (leaf_test_design._designer_prompt(60, kind="cpp", performance=settings),
                     leaf_test_design._designer_prompt(60, kind="cpp", performance=settings, declared=True),
                     leaf_test_design._reviewer_prompt(performance=True, language="cpp"),
                     leaf_test_design._reviewer_prompt(performance=True, declared=True, language="cpp")):
            # With no other number: each paragraph stands whole, once, as rendered with the judge's.
            self.assertEqual((told.count(counted), told.count(margin)), (1, 1))
            self.assertEqual(len(re.findall(r"finds more than \d+ of them", told)), 1)


if __name__ == "__main__":
    unittest.main()
