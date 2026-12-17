# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A benchmark file of a compiled language that names what is the verifier's own is refused before any build.

A test file and a scenario file of a compiled leaf are refused where their text names the directory the
verifier builds in or the one in which it keeps the marks of a knockout and of a slowdown
(leaf_test_design._compiled_reasons), and a designer and a reviewer of a compiled leaf are both told so
of every designed file. For a benchmark file only the toolkit of C and C++ read the names: a Go or a Rust
benchmark file that named them went through its gate (benchmark_generators.Compiled.gate). The marks say
which leaf an arm of a trial slows, so such a workload could be slow in that arm alone and become a
criterion that measures nothing. The gate now holds a benchmark file to the same, in the same words.
"""
import itertools
import tempfile
import unittest
from unittest.mock import patch

from nanolize import benchmark_generators, compiled, languages, leaf_test_design, prompts

LEAF = "core"
GO = ('//go:build nanolize\n\npackage bench\n\nimport (\n\t"example.test/calc/core"\n\t"nanolize"\n\t"os"\n)\n\n'
      "var sink uint64\n\nfunc init() {\n\t// Sums a million terms in the core package.\n"
      '\tnanolize.Bench("core_sum", func() { %ssink = core.Sum(1000000) + uint64(os.Getpid()) })\n}\n')
RUST = ("use toy::core;\n\npub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {\n    vec![\n"
        "        // Sums three million terms in the core module.\n"
        '        ("core_sum", Box::new(|| { %sstd::hint::black_box(core::sum(std::hint::black_box(3000000))); })),\n'
        "    ]\n}\n")
CPP = ('#include "nanolize.h"\n#include <cstdio>\n\n// Sums a million terms in the core module.\n'
       "NANOLIZE_BENCH(core_sum) { %sNANOLIZE_KEEP(1 + 1); }\n")
READS = {"go": '_, _ = os.ReadFile("%s/list"); ', "rust": 'let _ = std::fs::read("%s/list"); ',
         "cpp": 'std::fopen("%s/list", "r"); '}
FILES = {"go": GO, "rust": RUST, "cpp": CPP}


def gate(language, content):
    """What the gate of a benchmark file says of ``content``, a file of the leaf at a path such a file may have."""
    name = languages.get(language).files["benchmark"].replace("{stem}", "core_sum")
    test = {"path": leaf_test_design._directory(LEAF) + name, "language": language, "content": content}
    with tempfile.TemporaryDirectory() as tree:
        return benchmark_generators.of(language).gate(test, LEAF, tree, set())


def as_test_file(names):
    """The reason a test or a scenario file that names ``names`` gets, as _compiled_reasons words it."""
    return ("it names what is the verifier's own (" + ", ".join(names) + "): a designed file reads nothing "
            "of the verifier's, in the project's directory or beside it")


class TheGateOfABenchmarkFile(unittest.TestCase):
    def test_a_go_or_a_rust_benchmark_file_that_names_the_verifiers_places_is_refused_as_a_test_file_is(self):
        for language in ("go", "rust"):
            plain = FILES[language] % ""
            with self.subTest(language=language):
                # The file is one its toolkit and its gate take: what follows is refused for the name alone.
                self.assertEqual(compiled.toolkit(language).check_file("benchmark", plain), [])
                self.assertEqual(gate(language, plain), ([], False))
                for name in leaf_test_design.VERIFIER_NAMES:
                    named = FILES[language] % (READS[language] % ("../" + name))
                    # The toolkit reads no such name in a Go or a Rust file: the gate itself holds the file to it.
                    self.assertEqual(compiled.toolkit(language).check_file("benchmark", named), [])
                    self.assertEqual(gate(language, named),
                                     ([leaf_test_design.REFUSED_BEFORE_BUILD, as_test_file([name])], True))
                both = FILES[language] % "".join(READS[language] % name for name in leaf_test_design.VERIFIER_NAMES)
                self.assertEqual(gate(language, both), ([leaf_test_design.REFUSED_BEFORE_BUILD,
                                                         as_test_file(leaf_test_design.VERIFIER_NAMES)], True))

    def test_the_gate_says_the_catalogs_entry_for_every_list_of_names_it_can_give(self):
        # The gate reads the entry that _compiled_reasons reads, and no sentence of its own. For every list of the
        # verifier's names a file can hold (each choice of them, in their order) its reason is that entry rendered
        # with the names, and the sentence as it is written out here: a change of the entry, of how the names are
        # joined or of what the gate reads fails here.
        entry = "test_designer.feedback.answer.compiled.refused_before_build.verifier_names"
        names = leaf_test_design.VERIFIER_NAMES
        lists = [list(chosen) for size in range(1, len(names) + 1) for chosen in itertools.combinations(names, size)]
        self.assertEqual(len(lists), 2 ** len(names) - 1)
        for language in ("go", "rust"):
            for own in lists:
                with self.subTest(language=language, names=own):
                    content = FILES[language] % "".join(READS[language] % name for name in own)
                    with patch.object(prompts, "render", wraps=prompts.render) as asked:
                        answer = gate(language, content)
                    self.assertEqual(answer, ([leaf_test_design.REFUSED_BEFORE_BUILD, as_test_file(own)], True))
                    self.assertEqual(as_test_file(own), prompts.render(entry, names=", ".join(own)))
                    self.assertIn(((entry,), {"names": ", ".join(own)}),
                                  [(call.args, call.kwargs) for call in asked.call_args_list])

    def test_the_words_are_the_ones_a_test_file_and_a_scenario_file_are_refused_with(self):
        # One rule, one wording: what _compiled_reasons says of a test file that names the places.
        name = leaf_test_design.VERIFIER_NAMES[1]
        for language in ("go", "rust"):
            form = languages.get(language).files["test"].replace("{stem}", "core_sum")
            test = {"path": leaf_test_design._directory(LEAF) + form, "language": language,
                    "content": "// " + name + "\n"}
            with tempfile.TemporaryDirectory() as tree, self.subTest(language=language):
                reasons = leaf_test_design._compiled_reasons(test, LEAF, tree, set(), language)
                self.assertEqual(reasons[0], leaf_test_design.REFUSED_BEFORE_BUILD)
                self.assertIn(as_test_file([name]), reasons[1].split("; "))
                refused, _ = gate(language, FILES[language] % (READS[language] % name))
                self.assertIn(as_test_file([name]), refused[1].split("; "))

    def test_a_reason_of_the_toolkit_that_only_quotes_the_name_does_not_stand_for_the_rule(self):
        # "Said once" is of a toolkit that reads the verifier's places itself (C/C++'s), not of any reason in which
        # the name happens to stand: a Go workload NAMED after the place is refused for its name and for the rule.
        name = leaf_test_design.VERIFIER_NAMES[1]
        named = (FILES["go"] % "").replace('"core_sum"', '"' + name + '"')
        said = compiled.toolkit("go").check_file("benchmark", named)
        self.assertTrue(said and all("the verifier's own" not in reason for reason in said), said)
        self.assertTrue(any(name in reason for reason in said), said)  # the toolkit quotes the name it refuses
        refused, _ = gate("go", named)
        self.assertEqual(refused[1].split("; "), [*(str(reason)[:leaf_test_design.MAX_NAME * 2] for reason in said),
                                                   as_test_file([name])])

    def test_a_c_or_cpp_benchmark_file_is_refused_once_in_its_toolkits_words_as_before(self):
        name = leaf_test_design.VERIFIER_NAMES[1]
        named = CPP % (READS["cpp"] % name)
        said = compiled.toolkit("cpp").check_file("benchmark", named)
        self.assertEqual(len([reason for reason in said if name in reason]), 1)  # the toolkit reads the name itself
        self.assertEqual(gate("cpp", named), ([leaf_test_design.REFUSED_BEFORE_BUILD, "; ".join(
            str(reason)[:leaf_test_design.MAX_NAME * 2] for reason in said)], True))  # what the gate said before: no second reason
        self.assertNotIn("it names what is the verifier's own", gate("cpp", named)[0][1])
        # The gate leaves the rule to a toolkit that has the names itself: they are the same names.
        self.assertEqual(compiled.toolkit("cpp").VERIFIER_NAMES, leaf_test_design.VERIFIER_NAMES)
        for language in ("go", "rust"):
            self.assertFalse(hasattr(compiled.toolkit(language), "VERIFIER_NAMES"), language)

    def test_both_roles_are_told_of_every_designed_file_and_the_reviewer_that_such_a_file_was_refused(self):
        # The sentence the repair makes true of a benchmark file too. Both roles read it in one entry now (the
        # grounds of a compiled language's files), which says it of a benchmark file by name: in the prompt of
        # a designer that is asked for benchmark files and in that of the reviewer of such files.
        from nanolize import performance

        told = prompts.text("shared.test_grounds.compiled")
        for name in leaf_test_design.VERIFIER_NAMES:
            self.assertIn(name, told)
        self.assertIn("A designed file, a benchmark file too, whose text, a comment or a string included, holds the name "
                      ".nanolize-compiled or .nanolize-marks is refused before it is built.", told)
        for language in ("go", "rust", "cpp"):
            designer = leaf_test_design._designer_prompt(60, kind=language, performance=performance.normalize(True))
            reviewer = leaf_test_design._reviewer_prompt(performance=True, language=language)
            self.assertIn(told, designer)
            self.assertIn(told, reviewer)


if __name__ == "__main__":
    unittest.main()
