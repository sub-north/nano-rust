# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an author is told of the TypeScript compiler's errors when an installation step fails: the
places in its own files, the compiler's sentence from a closed table, and no word of the output."""

from __future__ import annotations

import json
import unittest

from nanolize import prompt_views, rewrite, ts_diagnostics
from nanolize.code_size import TOKENIZER

# What TypeScript 5.9.3 printed for one small project (tsc --noEmit), without colors and with them.
# src/plainer.ts imports a fixture of the tests, test/plainer.test.ts is a test.
PLAIN = (
    "src/index.ts(2,1): error TS6133: 'nothing' is declared but its value is never read.\n"
    "src/index.ts(2,25): error TS2307: Cannot find module './absent' or its corresponding type declarations.\n"
    "src/index.ts(3,14): error TS2322: Type 'number' is not assignable to type 'string'.\n"
    "src/plainer.ts(5,9): error TS6133: 'unused' is declared but its value is never read.\n"
    "src/plainer.ts(6,9): error TS2322: Type 'any[]' is not assignable to type 'Tree<string>'.\n"
    "  Type 'any[]' is not assignable to type '[string, Record<string, Tree<string>>]'.\n"
    '    Target requires 2 element(s) but source may have fewer.\n'
    "src/plainer.ts(6,9): error TS6133: 'tree' is declared but its value is never read.\n"
    "src/plainer.ts(7,28): error TS2322: Type 'string' is not assignable to type 'number'.\n"
    'src/plainer.ts(8,9): error TS2322: Type \'{ readonly token: "sk-ABC123"; readonly answer: 42; }\' is not assignable to type \'number\'.\n'
    "src/plainer.ts(8,9): error TS6133: 'leaked' is declared but its value is never read.\n"
    "src/plainer.ts(9,25): error TS2339: Property 'missing' does not exist on type 'Walker'.\n"
    "test/plainer.test.ts(2,7): error TS2322: Type 'number' is not assignable to type 'string'.\n"
    "test/plainer.test.ts(2,7): error TS6133: 'expected' is declared but its value is never read.\n"
)
PRETTY = (
    "\x1b[96msrc/index.ts\x1b[0m:\x1b[93m2\x1b[0m:\x1b[93m1\x1b[0m - \x1b[91merror\x1b[0m\x1b[90m TS6133: \x1b[0m'nothing' is declared but its value is never read.\n"
    '\n'
    "\x1b[7m2\x1b[0m import { nothing } from './absent'\n"
    '\x1b[7m \x1b[0m \x1b[91m~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\x1b[0m\n'
    '\n'
    "\x1b[96msrc/index.ts\x1b[0m:\x1b[93m2\x1b[0m:\x1b[93m25\x1b[0m - \x1b[91merror\x1b[0m\x1b[90m TS2307: \x1b[0mCannot find module './absent' or its corresponding type declarations.\n"
    '\n'
    "\x1b[7m2\x1b[0m import { nothing } from './absent'\n"
    '\x1b[7m \x1b[0m \x1b[91m                        ~~~~~~~~~~\x1b[0m\n'
    '\n'
    "\x1b[96msrc/index.ts\x1b[0m:\x1b[93m3\x1b[0m:\x1b[93m14\x1b[0m - \x1b[91merror\x1b[0m\x1b[90m TS2322: \x1b[0mType 'number' is not assignable to type 'string'.\n"
    '\n'
    '\x1b[7m3\x1b[0m export const value: string = plain(undefined)\n'
    '\x1b[7m \x1b[0m \x1b[91m             ~~~~~\x1b[0m\n'
    '\n'
    "\x1b[96msrc/plainer.ts\x1b[0m:\x1b[93m5\x1b[0m:\x1b[93m9\x1b[0m - \x1b[91merror\x1b[0m\x1b[90m TS6133: \x1b[0m'unused' is declared but its value is never read.\n"
    '\n'
    '\x1b[7m5\x1b[0m   const unused = 1\n'
    '\x1b[7m \x1b[0m \x1b[91m        ~~~~~~\x1b[0m\n'
    '\n'
    "\x1b[96msrc/plainer.ts\x1b[0m:\x1b[93m6\x1b[0m:\x1b[93m9\x1b[0m - \x1b[91merror\x1b[0m\x1b[90m TS2322: \x1b[0mType 'any[]' is not assignable to type 'Tree<string>'.\n"
    "  Type 'any[]' is not assignable to type '[string, Record<string, Tree<string>>]'.\n"
    '    Target requires 2 element(s) but source may have fewer.\n'
    '\n'
    '\x1b[7m6\x1b[0m   const tree: Tree<string> = [] as any[]\n'
    '\x1b[7m \x1b[0m \x1b[91m        ~~~~\x1b[0m\n'
    '\n'
    "\x1b[96msrc/plainer.ts\x1b[0m:\x1b[93m6\x1b[0m:\x1b[93m9\x1b[0m - \x1b[91merror\x1b[0m\x1b[90m TS6133: \x1b[0m'tree' is declared but its value is never read.\n"
    '\n'
    '\x1b[7m6\x1b[0m   const tree: Tree<string> = [] as any[]\n'
    '\x1b[7m \x1b[0m \x1b[91m        ~~~~\x1b[0m\n'
    '\n'
    "\x1b[96msrc/plainer.ts\x1b[0m:\x1b[93m7\x1b[0m:\x1b[93m28\x1b[0m - \x1b[91merror\x1b[0m\x1b[90m TS2322: \x1b[0mType 'string' is not assignable to type 'number'.\n"
    '\n'
    "\x1b[7m7\x1b[0m   const walker: Walker = { depth: 'deep', label: 'leaf' }\n"
    '\x1b[7m \x1b[0m \x1b[91m                           ~~~~~\x1b[0m\n'
    '\n'
    '  \x1b[96msrc/plainer.ts\x1b[0m:\x1b[93m2\x1b[0m:\x1b[93m27\x1b[0m\n'
    "    \x1b[7m2\x1b[0m export interface Walker { depth: number; label: 'inner' | 'leaf' }\n"
    '    \x1b[7m \x1b[0m \x1b[96m                          ~~~~~\x1b[0m\n'
    "    The expected type comes from property 'depth' which is declared here on type 'Walker'\n"
    '\n'
    '\x1b[96msrc/plainer.ts\x1b[0m:\x1b[93m8\x1b[0m:\x1b[93m9\x1b[0m - \x1b[91merror\x1b[0m\x1b[90m TS2322: \x1b[0mType \'{ readonly token: "sk-ABC123"; readonly answer: 42; }\' is not assignable to type \'number\'.\n'
    '\n'
    '\x1b[7m8\x1b[0m   const leaked: number = secretFixture\n'
    '\x1b[7m \x1b[0m \x1b[91m        ~~~~~~\x1b[0m\n'
    '\n'
    "\x1b[96msrc/plainer.ts\x1b[0m:\x1b[93m8\x1b[0m:\x1b[93m9\x1b[0m - \x1b[91merror\x1b[0m\x1b[90m TS6133: \x1b[0m'leaked' is declared but its value is never read.\n"
    '\n'
    '\x1b[7m8\x1b[0m   const leaked: number = secretFixture\n'
    '\x1b[7m \x1b[0m \x1b[91m        ~~~~~~\x1b[0m\n'
    '\n'
    "\x1b[96msrc/plainer.ts\x1b[0m:\x1b[93m9\x1b[0m:\x1b[93m25\x1b[0m - \x1b[91merror\x1b[0m\x1b[90m TS2339: \x1b[0mProperty 'missing' does not exist on type 'Walker'.\n"
    '\n'
    '\x1b[7m9\x1b[0m   return input + walker.missing\n'
    '\x1b[7m \x1b[0m \x1b[91m                        ~~~~~~~\x1b[0m\n'
    '\n'
    "\x1b[96mtest/plainer.test.ts\x1b[0m:\x1b[93m2\x1b[0m:\x1b[93m7\x1b[0m - \x1b[91merror\x1b[0m\x1b[90m TS2322: \x1b[0mType 'number' is not assignable to type 'string'.\n"
    '\n'
    "\x1b[7m2\x1b[0m const expected: string = plain('the expected secret')\n"
    '\x1b[7m \x1b[0m \x1b[91m      ~~~~~~~~\x1b[0m\n'
    '\n'
    "\x1b[96mtest/plainer.test.ts\x1b[0m:\x1b[93m2\x1b[0m:\x1b[93m7\x1b[0m - \x1b[91merror\x1b[0m\x1b[90m TS6133: \x1b[0m'expected' is declared but its value is never read.\n"
    '\n'
    "\x1b[7m2\x1b[0m const expected: string = plain('the expected secret')\n"
    '\x1b[7m \x1b[0m \x1b[91m      ~~~~~~~~\x1b[0m\n'
    '\n'
    '\n'
    'Found 12 errors in 3 files.\n'
    '\n'
    'Errors  Files\n'
    '     3  src/index.ts\x1b[90m:2\x1b[0m\n'
    '     7  src/plainer.ts\x1b[90m:5\x1b[0m\n'
    '     2  test/plainer.test.ts\x1b[90m:2\x1b[0m\n'
)

MIRRORS_PLAIN = (
    "__tests__/fixtures/src/index.ts(9,1): error TS2552: Cannot find name 'undefinedName'. Did you mean 'undefined'?\n"
    "app/(auth)/page.ts(1,29): error TS2304: Cannot find name 'missing'.\n"
    "test/src/index.ts(3,14): error TS2322: Type 'number' is not assignable to type 'string'.\n")
MIRRORS_PRETTY = (
    "__tests__/fixtures/src/index.ts:9:1 - error TS2552: Cannot find name 'undefinedName'. Did you mean 'undefined'?\n\n"
    "9 undefinedName\n  ~~~~~~~~~~~~~\n\n"
    "app/(auth)/page.ts:1:29 - error TS2304: Cannot find name 'missing'.\n\n"
    "1 export const page: string = missing\n                              ~~~~~~~\n\n"
    "test/src/index.ts:3:14 - error TS2322: Type 'number' is not assignable to type 'string'.\n\n"
    "3 export const wrong: string = 3\n               ~~~~~\n\n")

PLAN = {**prompt_views.PLAN, "baseline": {"total_tokens": 1000},
        "source_budget": {"metric": "tokens", "baseline_tokens": 1000, "target_tokens": 500, "target_percent": 50,
                          "tokenizer": TOKENIZER, "estimate_only": True},
        "inventory": {"src/index.ts": {}, "src/plainer.ts": {}, "src/kept.ts": {}}}
REPORT = {"changes": {"files": ["src/index.ts", "src/plainer.ts", "src/new.ts", "test/plainer.test.ts", "package.json"]}}
BUILD = {"name": "build", "argv": ["{npm}", "run", "build", "--prefix", "{repo}"]}


def failed(stdout, stderr="", **more):
    return {"name": "build", "status": "failed", "exit_code": 2, "stdout": stdout, "stderr": stderr, **more}


class ReadTests(unittest.TestCase):
    def test_both_forms_of_the_compilers_real_output_give_the_same_places(self):
        plain, pretty = (ts_diagnostics.of_step(PLAN, REPORT, BUILD, failed(text))["typescript_errors"] for text in (PLAIN, PRETTY))
        self.assertEqual(plain, pretty)
        self.assertEqual([(item["file"], item["line"], item["column"], item["code"]) for item in plain["errors"]],
                         [("src/index.ts", 2, 1, "TS6133"), ("src/index.ts", 2, 25, "TS2307"), ("src/index.ts", 3, 14, "TS2322"),
                          ("src/plainer.ts", 5, 9, "TS6133"), ("src/plainer.ts", 6, 9, "TS2322"), ("src/plainer.ts", 6, 9, "TS6133"),
                          ("src/plainer.ts", 7, 28, "TS2322"), ("src/plainer.ts", 8, 9, "TS2322"), ("src/plainer.ts", 8, 9, "TS6133"),
                          ("src/plainer.ts", 9, 25, "TS2339")])
        # The two diagnostics in the test file are counted and nothing of them is told.
        self.assertEqual((plain["elsewhere"], "more" in plain, "output_cut" in plain), (2, False, False))
        self.assertEqual(sorted(plain), ["elsewhere", "errors", "note"])
        self.assertEqual({key for item in plain["errors"] for key in item}, {"file", "line", "column", "code", "message"})

    def test_a_message_is_the_tables_sentence_and_holds_no_name_type_or_literal_of_the_output(self):
        told = ts_diagnostics.of_step(PLAN, REPORT, BUILD, failed(PLAIN))["typescript_errors"]
        messages = {(item["line"], item["code"]): item["message"] for item in told["errors"] if item["file"] == "src/plainer.ts"}
        self.assertEqual(messages, {
            (5, "TS6133"): "'…' is declared but its value is never read.",
            # The lines a diagnostic goes on with, each a sentence of the table too.
            (6, "TS2322"): "Type 'any[]' is not assignable to type '…'. Type 'any[]' is not assignable to type '…'. "
                           "Target requires 2 element(s) but source may have fewer.",
            (6, "TS6133"): "'…' is declared but its value is never read.",
            # Built-in types are shown.
            (7, "TS2322"): "Type 'string' is not assignable to type 'number'.",
            # The type of a fixture of the tests, which the compiler quoted in a file of the author's.
            (8, "TS2322"): "Type '…' is not assignable to type 'number'.",
            (8, "TS6133"): "'…' is declared but its value is never read.",
            (9, "TS2339"): "Property '…' does not exist on type '…'."})
        text = json.dumps(told, ensure_ascii=False)
        for word in ("sk-ABC123", "token", "secretFixture", "the expected secret", "plainer.test", "Walker", "Tree<",
                     "unused", "missing", "./absent", "nothing"):
            self.assertNotIn(word, text)

    def test_what_the_compiler_filled_in_is_shown_only_as_a_number_or_a_built_in_type(self):
        said = ts_diagnostics._said
        for message, code, expected in (
                ("Type 'string | undefined' is not assignable to type 'number'.", 2322,
                 "Type 'string | undefined' is not assignable to type 'number'."),
                ("Type 'Promise<void>' is not assignable to type 'Record<string, unknown>[]'.", 2322,
                 "Type 'Promise<void>' is not assignable to type 'Record<string, unknown>[]'."),
                ("Type '{ a: number; }' is not assignable to type 'string'.", 2322, "Type '…' is not assignable to type 'string'."),
                ("Type '\"left\"' is not assignable to type '\"right\" | \"up\"'.", 2322, "Type '…' is not assignable to type '…'."),
                ("Type '42' is not assignable to type 'string'.", 2322, "Type '…' is not assignable to type 'string'."),
                ("Expected 2 arguments, but got 1.", 2554, "Expected 2 arguments, but got 1."),
                ("Parameter 'value' implicitly has an 'any' type.", 7006, "Parameter '…' implicitly has an 'any' type."),
                ("Object is possibly 'undefined'.", 2532, "Object is possibly 'undefined'."),
                # Names the compiler lists without quotes are not shown either.
                ("Type '{}' is missing the following properties from type 'Options': secret, token", 2739,
                 "Type '{}' is missing the following properties from type '…': …"),
                ("Type 'never[]' is missing the following properties from type 'Walker': depth, label, and 3 more.", 2740,
                 "Type 'never[]' is missing the following properties from type '…': …, and 3 more.")):
            with self.subTest(message=message):
                self.assertEqual(said(message, [code]), expected)
        # A message that is not the compiler's sentence for its code, and a code the table does not hold.
        for message, code in (("the test's fixture holds the token sk-ABC123", 2322),
                              ("Type 'string' is not assignable to type 'number'. And more words.", 2322),
                              ("Type 'string' is not assignable to type 'number'.", 2345),
                              ("Some other sentence.", 99999)):
            with self.subTest(message=message):
                self.assertIsNone(said(message, [code]))

    def test_a_line_in_the_compilers_form_that_another_program_printed_tells_only_its_place(self):
        # A step can run code that prints such a line itself: of its words nothing passes.
        printed = ("src/plainer.ts(3,1): error TS2322: the expected value of the test is 42\n"
                   "  and its fixture is fixtures/secret.json\n"
                   "src/plainer.ts(4,1): error TS99999: Type 'string' is not assignable to type 'number'.\n")
        told = ts_diagnostics.of_step(PLAN, REPORT, BUILD, failed(printed))["typescript_errors"]
        self.assertEqual(told["errors"], [{"file": "src/plainer.ts", "line": 3, "column": 1, "code": "TS2322"},
                                          {"file": "src/plainer.ts", "line": 4, "column": 1, "code": "TS99999"}])


class PlaceTests(unittest.TestCase):
    def test_a_file_is_named_only_as_a_path_of_the_jobs_own_record(self):
        files = ts_diagnostics.own_files(PLAN, REPORT)
        # Where the candidate differs from the original, and the original's production source; never a test by
        # its path, a file of the verifier's or anything of a dependency, whatever the record holds.
        self.assertEqual(files, {"src/index.ts", "src/plainer.ts", "src/new.ts", "src/kept.ts"})
        self.assertEqual(ts_diagnostics.own_files({"inventory": {"node_modules/x/index.ts": {}, "src/a.test.ts": {},
                                                                 "vitest.config.ts": {}, "tsconfig.json": {}, "src/a.ts": {}}}, {}),
                         {"src/a.ts"})
        # Nor what the checks read, whatever its name: a fixture beside the source, a directory of helpers.
        read = {"changes": {"files": ["src/a.ts", "src/fixtures.ts", "helpers/make.ts", "helpersmith.ts"]},
                "verification_input_paths": ["src/fixtures.ts", "helpers/", "src/a.test.ts"]}
        self.assertEqual(ts_diagnostics.own_files({"inventory": {}}, read), {"src/a.ts", "helpersmith.ts"})
        placed = ts_diagnostics.placed
        for printed, expected in (("src/plainer.ts", "src/plainer.ts"), ("./src/plainer.ts", "src/plainer.ts"),
                                  ("src\\plainer.ts", "src/plainer.ts"),
                                  # Only the whole path: not one that ends with a file of the author's (a test's
                                  # mirror of the source, a fixture's), not one that such a file ends with, and not
                                  # one printed from another directory, whose place the record does not hold.
                                  ("test/src/plainer.ts", None), ("__tests__/fixtures/src/index.ts", None),
                                  ("plainer.ts", None), ("index.ts", None), ("/scratch/copy/repo/src/plainer.ts", None),
                                  ("/src/plainer.ts", None),
                                  ("../src/plainer.ts", None), ("../outside/src/plainer.ts", None), ("src/other.ts", None),
                                  ("test/plainer.test.ts", None), ("node_modules/typescript/lib/lib.d.ts", None), ("", None)):
            with self.subTest(printed=printed):
                self.assertEqual(placed(printed, files), expected)

    def test_an_error_in_a_tests_mirror_of_a_source_file_is_counted_and_not_told_as_the_authors(self):
        # What TypeScript 5.9.3 printed for a project with src/index.ts, test/src/index.ts and
        # __tests__/fixtures/src/index.ts, in both forms. Before, the end of each path was matched, and both
        # errors were told as errors of the author's src/index.ts, with the test's line and sentence.
        files = frozenset({"src/index.ts"})
        for output in (MIRRORS_PLAIN, MIRRORS_PRETTY):
            with self.subTest(output=output[:20]):
                told = ts_diagnostics.for_author(output, files)
                self.assertEqual((told["errors"], told["elsewhere"]), ([], 3))
                self.assertNotIn("more", told)
        # The same lines for the author of the file with parentheses in its path (a route group): its error is
        # read in the plain form too (before, the line was neither told nor counted, and where it was the only
        # error the feedback held the exit code alone).
        for output in (MIRRORS_PLAIN, MIRRORS_PRETTY):
            told = ts_diagnostics.for_author(output, frozenset({"app/(auth)/page.ts"}))
            self.assertEqual(told["errors"], [{"file": "app/(auth)/page.ts", "line": 1, "column": 29, "code": "TS2304",
                                               "message": "Cannot find name '…'."}])
            self.assertEqual(told["elsewhere"], 2)
        alone = ts_diagnostics.for_author("app/(auth)/page.tsx(3,7): error TS2304: Cannot find name 'x'.\n", frozenset())
        self.assertEqual((alone["errors"], alone["elsewhere"]), ([], 1))
        # Printed from another directory (the compiler then writes ../): counted.
        above = ts_diagnostics.for_author("../src/index.ts(3,14): error TS2322: Type 'number' is not assignable to type 'string'.\n", files)
        self.assertEqual((above["errors"], above["elsewhere"]), ([], 1))

    def test_more_than_the_limit_is_counted_and_so_is_what_has_no_place(self):
        lines = ["src/plainer.ts(%d,1): error TS7030: Not all code paths return a value." % (index + 1) for index in range(27)]
        lines += ["error TS5083: Cannot read file '/copy/tsconfig.json'.", "test/a.test.ts(1,1): error TS1109: Expression expected.",
                  lines[0]]                                                     # the same diagnostic again: counted once
        told = ts_diagnostics.for_author("\n".join(lines), ts_diagnostics.own_files(PLAN, REPORT), cut=True)
        self.assertEqual((len(told["errors"]), told["more"], told["elsewhere"], told["output_cut"]),
                         (ts_diagnostics.LISTED, 7, 2, True))
        self.assertEqual(told["errors"][-1], {"file": "src/plainer.ts", "line": 20, "column": 1, "code": "TS7030",
                                              "message": "Not all code paths return a value."})
        long = "src/plainer.ts(1,1): error TS2322: Type '" + "string | " * 9 + "number' is not assignable to type 'string'.\n" + (
            "  Type 'number' is not assignable to type 'string'.\n" * 3)
        message = ts_diagnostics.for_author(long, {"src/plainer.ts"})["errors"][0]["message"]
        self.assertLessEqual(len(message), ts_diagnostics.MESSAGE)
        self.assertEqual(message.count("Type 'number' is not assignable to type 'string'."), 2)  # two lines it goes on with


class FeedbackTests(unittest.TestCase):
    def feedback(self, checks, results):
        return rewrite.safe_feedback(PLAN, REPORT, 0, True, {"status": "failed", "checks": checks, "results": results})

    def test_a_failed_build_of_a_node_project_names_the_compilers_errors_in_the_authors_files(self):
        real = ("\n> superjson@2.2.7 build\n> tsc\n\nsrc/plainer.ts(177,7): error TS2322: Type 'any[]' is not assignable to type "
                "'Tree<TypeAnnotation>'.\n  Target requires 1 element(s) but source may have fewer.\n")
        install = {"name": "install-dependencies", "argv": ["{npm}", "ci", "--prefix", "{repo}"]}
        pack = {"name": "pack", "argv": ["{npm}", "pack", "{repo}"]}
        feedback = self.feedback([install, BUILD, pack], [
            {"name": "install-dependencies", "status": "passed", "exit_code": 0, "stdout": "", "stderr": ""},
            failed(real), {"name": "pack", "status": "not_run", "exit_code": None, "reason": "previous_installation_step_failed"}])
        build, later = feedback["installation_obligations"]
        self.assertEqual({key: value for key, value in build.items() if key != "typescript_errors"},
                         {"id": "installation-2", "status": "failed", "exit_code": 2})     # what it always held
        self.assertEqual(build["typescript_errors"]["errors"], [{
            "file": "src/plainer.ts", "line": 177, "column": 7, "code": "TS2322",
            "message": "Type 'any[]' is not assignable to type '…'. Target requires 1 element(s) but source may have fewer."}])
        # Not "Your workspace cannot run this compiler": a session that is lent the project's installed packages
        # holds it. What no job's workspace has is the project's tsconfig.json, so its self-check does not ask.
        self.assertIn("In a job the self-check of your workspace does not check your files under the project's compiler "
                      "options, and every failure of the step costs another repair", build["typescript_errors"]["note"])
        self.assertEqual(later, {"id": "installation-3", "status": "not_run", "exit_code": None})

    def test_a_step_without_diagnostics_and_a_step_of_python_are_told_as_before(self):
        # A build that failed for another reason: the exit code, as it was.
        other = self.feedback([BUILD], [failed("\n> tool@1.0.0 build\n> rollup -c\n\n[!] Error: Could not resolve entry module\n")])
        self.assertEqual(other["installation_obligations"], [{"id": "installation-1", "status": "failed", "exit_code": 2}])
        # A Python step whose output holds such lines: not read, and the feedback is what it was.
        python = {"name": "build", "argv": ["{python}", "-m", "build", "{repo}"]}
        with_lines, without = (self.feedback([python], [failed(text)]) for text in (PLAIN, ""))
        self.assertEqual(with_lines, without)
        self.assertNotIn("typescript_errors", json.dumps(with_lines))
        # And a Node step that passed says nothing.
        passed = self.feedback([BUILD], [{"name": "build", "status": "passed", "exit_code": 0, "stdout": PLAIN, "stderr": ""}])
        self.assertEqual(passed["installation_obligations"], [])


if __name__ == "__main__":
    unittest.main()
