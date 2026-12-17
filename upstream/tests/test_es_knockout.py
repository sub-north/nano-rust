# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The knockout of ES modules: what a JavaScript or TypeScript file is rewritten to, what a knocked
file does when Node runs it, how a knocked run is read from its report, and a leaf of such files in
the validity step."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import code_index_fixture

from nanolize import capability_verification as scoped
from nanolize import (
    codegraph_tool,
    es_knockout,
    es_modules,
    execution,
    graph_contract,
    understanding,
)
from nanolize import leaf_test_validity as validity
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import freeze
from nanolize.leaf_test_validity import parse_junit

NODE = shutil.which("node")
POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 300, "strict": True, "knockout_scope": "declared",
          "max_workers": 1}

TYPED = '''"use client";
import { other } from "./other";
export function over(a: string): string;
export function over(a: number): number;
export function over(a: any): any { return a; }
declare function ghost(a: number): void;
export const arrow = (a: number) => a + 1;
export const record = (a: number) => ({ a });
export async function later(v: number) { return v; }
export function* each(vs: number[]) { yield* vs; }
export const TABLE = [arrow(1), over(2)];
export abstract class Shape {
  handler = (e: number) => { this.go(e); };
  constructor(private readonly side: number) { other(side); }
  get area(): number { return this.side ** 2; }
  go(e: number) { return e; }
  abstract name(): string;
  [Symbol.iterator]() { return [][Symbol.iterator](); }
}
function outer() {
  "use strict";
  function inner() { return 1; }
  return inner;
}
export const provider = { start() { return 1; } };
'''

# A module that runs its own functions while it is loaded, in every form a function has.
MODULE = '''export function double(value) { return value * 2; }
export const triple = (value) => value * 3;
export const TABLE = [double(1), triple(1)];
export async function later(value) { return value; }
export function* each(values) { yield* values; }
export class Box {
  constructor(value) { this.value = value; }
  get twice() { return this.value * 2; }
  static of(value) { return new Box(value); }
}
export const BOX = new Box(2);
function maker() { return function made() { return 7; }; }
export const made = maker();
'''
PROBE = '''import * as lib from "./lib.mjs";
const thrown = (run) => { try { run(); return null; } catch (error) { return error.message; } };
const seen = { table: lib.TABLE, value: lib.BOX.value };
seen.double = thrown(() => lib.double(1));
seen.triple = thrown(() => lib.triple(1));
seen.made = thrown(() => lib.made());
seen.instance = thrown(() => new lib.Box(1));
seen.getter = thrown(() => lib.BOX.twice);
seen.method = thrown(() => lib.Box.of(1));
let values, promise;
seen.generator_called = thrown(() => { values = lib.each([1]); });
seen.generator = thrown(() => values.next());
seen.async_called = thrown(() => { promise = lib.later(1); });
seen.async = await promise.then(() => null, (error) => error.message);
console.log(JSON.stringify(seen));
'''

# What vitest writes (0.34 and 3.2 alike, recorded from runs of a real one; host and times replaced): the
# original's report of two test files, and the report of the same run with src/calc.ts knocked out. Two cases
# of the first file call the leaf and fail; "table" reads what the module made while it was loaded and passes;
# the second file imports a module whose top level calls the leaf, no longer loads and is one failed case
# named after the file.
VITEST = '''<?xml version="1.0" encoding="UTF-8" ?>
<testsuites name="vitest tests" tests="4" failures="0" errors="0" time="7.9">
    <testsuite name="tests/calc.test.ts" timestamp="2026-01-01T00:00:00.000Z" hostname="host" tests="3" failures="0" errors="0" skipped="0" time="0.002">
        <testcase classname="tests/calc.test.ts" name="group &gt; adds" time="0.001">
        </testcase>
        <testcase classname="tests/calc.test.ts" name="doubles" time="0">
        </testcase>
        <testcase classname="tests/calc.test.ts" name="table" time="0">
        </testcase>
    </testsuite>
    <testsuite name="tests/setup.test.ts" timestamp="2026-01-01T00:00:00.000Z" hostname="host" tests="1" failures="0" errors="0" skipped="0" time="0.002">
        <testcase classname="tests/setup.test.ts" name="ready" time="0">
        </testcase>
    </testsuite>
</testsuites>
'''
VITEST_KNOCKED = '''<?xml version="1.0" encoding="UTF-8" ?>
<testsuites name="vitest tests" tests="4" failures="3" errors="0" time="8.1">
    <testsuite name="tests/calc.test.ts" timestamp="2026-01-01T00:00:00.000Z" hostname="host" tests="3" failures="2" errors="0" skipped="0" time="0.009">
        <testcase classname="tests/calc.test.ts" name="group &gt; adds" time="0.005">
            <failure message="nanolize knockout" type="Error">
Error: nanolize knockout
 ❯ __nanolize_knocked_619e4b1b src/calc.ts:8:359
 ❯ Module.add src/calc.ts:1:53
 ❯ tests/calc.test.ts:4:29
            </failure>
        </testcase>
        <testcase classname="tests/calc.test.ts" name="doubles" time="0.002">
            <failure message="nanolize knockout" type="Error">
Error: nanolize knockout
 ❯ __nanolize_knocked_619e4b1b src/calc.ts:8:359
 ❯ Module.twice src/calc.ts:4:50
 ❯ tests/calc.test.ts:6:32
            </failure>
        </testcase>
        <testcase classname="tests/calc.test.ts" name="table" time="0.001">
        </testcase>
    </testsuite>
    <testsuite name="tests/setup.test.ts" timestamp="2026-01-01T00:00:00.000Z" hostname="host" tests="1" failures="1" errors="0" skipped="0" time="0">
        <testcase classname="tests/setup.test.ts" name="tests/setup.test.ts" time="0">
            <failure message="nanolize knockout" type="Error">
Error: nanolize knockout
 ❯ __nanolize_knocked_619e4b1b src/calc.ts:8:359
 ❯ Module.twice src/calc.ts:4:50
 ❯ src/setup.ts:2:30
 ❯ tests/setup.test.ts:2:31
            </failure>
        </testcase>
    </testsuite>
</testsuites>
'''
VITEST_EMPTY = '<?xml version="1.0" encoding="UTF-8" ?>\n<testsuites name="vitest tests" tests="0" failures="0" errors="0" time="0">\n</testsuites>\n'


# Recorded from the Node test runner (Node 20.18.1) with a leaf knocked out, in its TAP and in its list: two
# cases whose names look like a path and like a file, a ``describe`` whose own body calls the leaf, and a test
# file that calls it at its top level. The tree's path is replaced.
NODE_NAMES_TAP = "TAP version 13\n# Subtest: joins a/b paths\nnot ok 1 - joins a/b paths\n  ---\n  duration_ms: 0.824365\n  location: '/tree/test/names.test.mjs:4:1'\n  failureType: 'testCodeFailure'\n  error: 'nanolize knockout'\n  code: 'ERR_TEST_FAILURE'\n  stack: |-\n    __nanolize_knocked_6be9ad0d (file:///tree/src/leaf.mjs:5:568)\n    add (file:///tree/src/leaf.mjs:1:78)\n    TestContext.<anonymous> (file:///tree/test/names.test.mjs:4:46)\n    Test.runInAsyncScope (node:async_hooks:206:9)\n    Test.run (node:internal/test_runner/test:796:25)\n    Test.processPendingSubtests (node:internal/test_runner/test:527:18)\n    node:internal/test_runner/harness:255:12\n    node:internal/process/task_queues:140:7\n    AsyncResource.runInAsyncScope (node:async_hooks:206:9)\n    AsyncResource.runMicrotask (node:internal/process/task_queues:137:8)\n  ...\n# Subtest: reads config.js\nnot ok 2 - reads config.js\n  ---\n  duration_ms: 0.085109\n  location: '/tree/test/names.test.mjs:5:1'\n  failureType: 'testCodeFailure'\n  error: 'nanolize knockout'\n  code: 'ERR_TEST_FAILURE'\n  stack: |-\n"
NODE_NAMES_SPEC = '✖ joins a/b paths (0.822503ms)\n  Error: nanolize knockout\n      at __nanolize_knocked_6be9ad0d (file:///tree/src/leaf.mjs:5:568)\n      at add (file:///tree/src/leaf.mjs:1:78)\n      at TestContext.<anonymous> (file:///tree/test/names.test.mjs:4:46)\n      at Test.runInAsyncScope (node:async_hooks:206:9)\n      at Test.run (node:internal/test_runner/test:796:25)\n      at Test.processPendingSubtests (node:internal/test_runner/test:527:18)\n      at node:internal/test_runner/harness:255:12\n      at node:internal/process/task_queues:140:7\n      at AsyncResource.runInAsyncScope (node:async_hooks:206:9)\n      at AsyncResource.runMicrotask (node:internal/process/task_queues:137:8)\n\n✖ reads config.js (0.082565ms)\n  Error: nanolize knockout\n      at __nanolize_knocked_6be9ad0d (file:///tree/src/leaf.mjs:5:568)\n'
NODE_SUITE_TAP = "TAP version 13\n# Subtest: sums\nnot ok 1 - sums\n  ---\n  duration_ms: 0.534998\n  type: 'suite'\n  location: '/tree/test/suite.test.mjs:4:1'\n  failureType: 'testCodeFailure'\n  error: 'nanolize knockout'\n  code: 'ERR_TEST_FAILURE'\n  stack: |-\n    __nanolize_knocked_6be9ad0d (file:///tree/src/leaf.mjs:5:568)\n    add (file:///tree/src/leaf.mjs:1:78)\n    SuiteContext.<anonymous> (file:///tree/test/suite.test.mjs:4:43)\n    Suite.runInAsyncScope (node:async_hooks:206:9)\n    new Suite (node:internal/test_runner/test:1087:26)\n    Test.createSubtest (node:internal/test_runner/test:591:18)\n    run (node:internal/test_runner/harness:265:28)\n    test (node:internal/test_runner/harness:278:12)\n    file:///tree/test/suite.test.mjs:4:1\n    ModuleJob.run (node:internal/modules/esm/module_job:234:25)\n  ...\n"
NODE_SUITE_SPEC = '✖ sums (0.551984ms)\n  Error: nanolize knockout\n      at __nanolize_knocked_6be9ad0d (file:///tree/src/leaf.mjs:5:568)\n      at add (file:///tree/src/leaf.mjs:1:78)\n      at SuiteContext.<anonymous> (file:///tree/test/suite.test.mjs:4:43)\n      at Suite.runInAsyncScope (node:async_hooks:206:9)\n      at new Suite (node:internal/test_runner/test:1087:26)\n      at Test.createSubtest (node:internal/test_runner/test:591:18)\n      at run (node:internal/test_runner/harness:265:28)\n      at test (node:internal/test_runner/harness:278:12)\n      at file:///tree/test/suite.test.mjs:4:1\n      at ModuleJob.run (node:internal/modules/esm/module_job:234:25)\n\n'
NODE_FILE_TAP = 'TAP version 13\n# file:///tree/src/leaf.mjs:5\n# function __nanolize_knocked_6be9ad0d() { try { var all = Object(globalThis), state = all.__nanolize_knockout, open = state ? Object.keys(state.open) : []; if (open.length) { var limit = all.Error.stackTraceLimit; all.Error.stackTraceLimit = Infinity; var stack = String(new all.Error().stack).split("\\\\\\\\").join("/"); all.Error.stackTraceLimit = limit; try { stack += all.decodeURI(stack); } catch (error) { limit = 0; } for (var index = 0; index < open.length; index += 1) { if (stack.indexOf(open[index]) !== -1) { return; } } } } catch (error) { all = null; } throw new Error("nanolize knockout"); }\n#                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        ^\n# Error: nanolize knockout\n#     at __nanolize_knocked_6be9ad0d (file:///tree/src/leaf.mjs:5:568)\n#     at add (file:///tree/src/leaf.mjs:1:78)\n#     at file:///tree/test/eager.test.mjs:3:18\n#     at ModuleJob.run (node:internal/modules/esm/module_job:234:25)\n#     at async ModuleLoader.import (node:internal/modules/esm/loader:473:24)\n#     at async asyncRunEntryPointWithESMLoader (node:internal/modules/run_main:122:5)\n# Node.js v20.18.1\n# Subtest: /tree/test/eager.test.mjs\nnot ok 1 - /tree/test/eager.test.mjs\n  ---\n  duration_ms: 30.62849\n  location: \'/tree/test/eager.test.mjs:1:1\'\n  failureType: \'testCodeFailure\'\n  exitCode: 1\n  signal: ~\n  error: \'test failed\'\n  code: \'ERR_TEST_FAILURE\'\n  ...\n1..1\n'

def named(matrix):
    """A knockout matrix with each failed case under its own name, without the class a report gives it: the
    Node test runner's JUnit report names a case's class ``test`` on Node 20 and by its file on a later Node."""
    return {check: {leaf: {**pair, **({"failed_cases": [case.rpartition("::")[2] for case in pair["failed_cases"]]}
                                      if "failed_cases" in pair else {})} for leaf, pair in pairs.items()}
            for check, pairs in matrix.items()}


def lines_before_the_end(text):
    """The lines of a knocked file without what a knockout adds at its end."""
    return text[:text.rindex("\n;__nanolize_load_")].splitlines()


class RewriteTests(unittest.TestCase):
    def test_every_body_is_given_the_call_and_nothing_else_of_the_file_changes(self):
        found = es_knockout.knock(TYPED, "src/shape.ts")
        before, after = TYPED.splitlines(), lines_before_the_end(found["text"])
        mark = hashlib.sha256(b"src/shape.ts").hexdigest()[:8]
        call = "__nanolize_knocked_" + mark + "()"
        self.assertEqual(len(after), len(before))  # no line is added before the end: a stack trace names the original's lines
        changed = {index + 1: line for index, (old, line) in enumerate(zip(before, after)) if old != line}
        # A block for a block (after its directives), an expression for an expression, the member with a computed
        # name and the method of an object literal among them; signatures and declarations are as they were.
        # The file's first statement, after its directive, is told that the module starts to load, behind a
        # comment that turns a linter off for what is added from there on.
        self.assertEqual(changed, {
            2: '/* eslint-disable */ __nanolize_load_%s(); import { other } from "./other";' % mark,
            5: "export function over(a: any): any { %s; return a; }" % call,
            7: "export const arrow = (a: number) => (%s, (a + 1));" % call,
            8: "export const record = (a: number) => (%s, (({ a })));" % call,
            9: "export async function later(v: number) { %s; return v; }" % call,
            10: "export function* each(vs: number[]) { %s; yield* vs; }" % call,
            13: "  handler = (e: number) => { %s; this.go(e); };" % call,
            14: "  constructor(private readonly side: number) { %s; other(side); }" % call,
            15: "  get area(): number { %s; return this.side ** 2; }" % call,
            16: "  go(e: number) { %s; return e; }" % call,
            18: "  [Symbol.iterator]() { %s; return [][Symbol.iterator](); }" % call,
            21: '  "use strict"; %s;' % call,
            22: "  function inner() { %s; return 1; }" % call,
            25: "export const provider = { start() { %s; return 1; } };" % call})
        self.assertEqual(found["bodies"], 13)
        self.assertEqual(found["unreplaced"], ["src/shape.ts:ghost (declaration)", "src/shape.ts:over (overload)"])
        # What is added at the end: the module has loaded, and the two functions, named after the file.
        end = found["text"][len("\n".join(after)):]
        self.assertRegex(end, r"\A\n\n;__nanolize_load_%s\(-1\);\nfunction __nanolize_load_%s\(step = 1\) \{.*\}\n"
                              r'function __nanolize_knocked_%s\(\) \{.*throw new Error\("nanolize knockout"\); \}\n\Z'
                              % (mark, mark, mark))
        self.assertNotEqual(es_knockout.knock(TYPED, "src/other.ts")["text"], found["text"])
        # The reader reads the knocked file as it read the original, with the one function more.
        self.assertTrue(es_modules.read(found["text"], "src/shape.ts")["complete"])
        self.assertEqual(validity.KNOCKED, es_knockout.KNOCKED)

    def test_a_comma_in_the_type_behind_an_arrows_expression_does_not_end_it(self):
        # Before: the expression of an arrow ended for the reader at the first comma of the type behind ``as``.
        # The call written around what it took left ``(call(), (Object.create(null) as Record<string)), Value>;``,
        # a file that no parser reads: the test file of a leaf of 112 files did not load, its 29 cases were
        # gone, and the leaf had no valid test.
        mark = hashlib.sha256(b"src/x.ts").hexdigest()[:8]
        call = "__nanolize_knocked_" + mark + "()"

        def written(text):
            found = es_knockout.knock(text, "src/x.ts")
            lines = lines_before_the_end(found["text"])
            lines[0] = lines[0].replace("/* eslint-disable */ __nanolize_load_%s(); " % mark, "")
            return found["unreplaced"], lines
        self.assertEqual(written("export const plainRecord = <Value>(): Record<string, Value> =>\n"
                                 "  Object.create(null) as Record<string, Value>;\n"),
                         ([], ["export const plainRecord = <Value>(): Record<string, Value> =>",
                               "  (%s, (Object.create(null) as Record<string, Value>));" % call]))
        for line, expected in (
                ("export const a = () => make() as Map<string, Array<number>>;",
                 "export const a = () => (%s, (make() as Map<string, Array<number>>));"),
                ("export const b = (x: unknown) => x as [string, number];",
                 "export const b = (x: unknown) => (%s, (x as [string, number]));"),
                ("export const c = (x: unknown) => x as {a: 1, b: 2};",
                 "export const c = (x: unknown) => (%s, (x as {a: 1, b: 2}));"),
                ("export const d = () => ({a: 1}) satisfies Record<string, number>;",
                 "export const d = () => (%s, (({a: 1}) satisfies Record<string, number>));"),
                ("export const e = <T,>(x: T) => x as T extends string ? [T, T] : never;",
                 "export const e = <T,>(x: T) => (%s, (x as T extends string ? [T, T] : never));"),
                ("export const f = (x: unknown) => <Record<string, number>>x;",
                 "export const f = (x: unknown) => (%s, (<Record<string, number>>x));"),
                # The type arguments of a tag before its template.
                ("export const q = () => tag<string, number>`select ${1}`;",
                 "export const q = () => (%s, (tag<string, number>`select ${1}`));"),
                # An arrow that is an argument: its own type's comma is the type's, the next is the call's.
                ("export const list = run((a: number) => a as Pair<number, number>, 3 > 2);",
                 "export const list = run((a: number) => (%s, (a as Pair<number, number>)), 3 > 2);")):
            self.assertEqual(written(line + "\n"), ([], [expected % call]), line)
        # A type that ends its line ends the expression where the next line does not go on with it.
        self.assertEqual(written("export const m = () =>\n  value as Record<\n    string,\n    number\n  >\n"
                                 "export const n = () => 1\n"),
                         ([], ["export const m = () =>", "  (%s, (value as Record<" % call, "    string,", "    number", "  >))",
                               "export const n = () => (%s, (1))" % call]))

    def test_a_place_whose_rewriting_would_leave_a_file_that_does_not_parse_is_left_as_it_was_and_named(self):
        # The type arguments of a name that no call follows: the reader ends the expression at their comma. A
        # call written around what it took would stand inside the ``<...>``; the place is left and named, and the
        # file's other functions are knocked out.
        mark = hashlib.sha256(b"src/x.ts").hexdigest()[:8]
        text = ("export const make = () => create<string, number>;\nexport function other() { return 1; }\n"
                "export const more = () => pair<Left,\n  Right>\nexport const last = (a: number, b: number) => [a, b > 1];\n")
        found = es_knockout.knock(text, "src/x.ts")
        lines = lines_before_the_end(found["text"])
        self.assertEqual(found["unreplaced"], ["src/x.ts:make (undecided)", "src/x.ts:more (undecided)"])
        self.assertEqual((lines[0].split("; ", 1)[1], lines[2], lines[3]), tuple(text.splitlines()[index] for index in (0, 2, 3)))
        self.assertEqual(lines[1], "export function other() { __nanolize_knocked_%s(); return 1; }" % mark)
        # A comparison behind a comma is a value's, and ends nothing: the array's arrow is replaced.
        self.assertEqual(lines[4], "export const last = (a: number, b: number) => (__nanolize_knocked_%s(), ([a, b > 1]));" % mark)
        self.assertEqual((found["bodies"], found["replaced"]), (2, ["src/x.ts:last", "src/x.ts:other"]))
        # What ends a type behind the comma: a separator, a closing bracket, the file's end, a statement's
        # first word on a new line, a template (a tag's type arguments stand before one). A value does not.
        def cut(text):
            module = es_modules._Module(text, "src/x.ts")
            return es_knockout._cut(module, next(j for j in range(module.size) if module.P(j, ",")))
        self.assertEqual([cut(text) for text in ("a<A, B>;", "a<A, B>)", "a<A, B>", "a<A, B>\nconst c = 1", "a<A, B>`x`",
                                                 "a<A, Array<B>>;", "a, b > c;", "a, b >\n  c", "a < (b, c) > d;")],
                         [True, True, True, True, True, True, False, False, False])
        # A constructor whose super(...) goes on as an expression: a statement written behind the call would
        # stand inside it. (Before: ``super(e); call();, (this.title = e)``, which no parser reads.)
        found = es_knockout.knock("export class E extends Error {\n  constructor(e) {\n    super(e), (this.title = e);\n  }\n"
                                  "  other() { return 1; }\n}\nexport class F extends Error {\n  constructor(e) {\n    super(e)\n"
                                  "    this.title = e\n  }\n}\n", "src/y.js")
        lines = lines_before_the_end(found["text"])
        self.assertEqual(found["unreplaced"], ["src/y.js:E::constructor (undecided)"])
        self.assertEqual((lines[2], lines[8]), ("    super(e), (this.title = e);",
                                               "    super(e); __nanolize_knocked_%s();" % hashlib.sha256(b"src/y.js").hexdigest()[:8]))
        self.assertEqual(found["replaced"], ["src/y.js:E::other", "src/y.js:F::constructor"])

    def test_a_file_that_is_not_read_to_its_end_and_a_file_without_a_body_are_left_whole(self):
        broken = "export function a() { return `never closed; }\nexport function b() { return 1; }\n"
        self.assertEqual(es_knockout.knock(broken, "src/broken.js"),
                         {"text": broken, "bodies": 0, "unreplaced": ["src/broken.js (unread)"], "replaced": [], "reader": 0})
        types = "export interface Point { x: number }\nexport declare function at(p: Point): number;\n"
        self.assertEqual(es_knockout.knock(types, "src/types.ts"),
                         {"text": types, "bodies": 0, "unreplaced": ["src/types.ts:at (declaration)"], "replaced": [], "reader": 0})
        # A rewritten text that the reader does not read as it read the original is not written.
        with patch.object(es_knockout, "_CALL", "function {call}() {{ throw new Error({marker}); `"):
            self.assertEqual(es_knockout.knock("export const f = () => 1;\n", "src/f.js"),
                             {"text": "export const f = () => 1;\n", "bodies": 0, "unreplaced": ["src/f.js (unwritten)"],
                              "replaced": [], "reader": 0})

    def test_the_functions_of_an_indexed_tree_are_the_index_s_and_what_the_reader_places_beside_them(self):
        # The index says what a function is; a place of it without a body is named. What the reader finds and
        # the index does not list is replaced by the reader's place, and a callback is named as it is without an index.
        text = ('export function add(a, b) { return a + b; }\nexport const gen = function* () { yield add(1, 2); };\n'
                'registry.on("x", () => add(1, 2));\nexport const api = { start() { return 1; } };\n')
        start = (4, text.splitlines()[3].index("start()"), "api::start")
        found = es_knockout.knock(text, "src/a.mjs", places=[(1, 7, "add"), start, (3, 0, "registry")])
        self.assertEqual((found["bodies"], found["reader"]), (3, 1))
        self.assertEqual(found["replaced"], ["src/a.mjs:add", "src/a.mjs:api::start", "src/a.mjs:gen"])
        self.assertEqual(found["unreplaced"], ["src/a.mjs:registry (undecided)", "src/a.mjs:line 3 (arrow)"])
        # Where the index lists every function the reader places, nothing is the reader's.
        whole = es_knockout.knock(text, "src/a.mjs", places=[(1, 7, "add"), start, (2, 19, "gen")])
        self.assertEqual((whole["bodies"], whole["reader"], whole["unreplaced"]), (3, 0, ["src/a.mjs:line 3 (arrow)"]))
        self.assertEqual(es_knockout.knock(text, "src/a.mjs", places=[])["reader"], 3)

    def test_a_place_of_the_index_that_is_a_type_is_no_function(self):
        # A defect of main, found with the indexes of two projects: a structure index lists a property whose type
        # is a function type as a method. Read from its name it is an arrow whose expression is the type it
        # returns, and the call written around that (``=> (call(), (Promise<void>))``) left a file that no parser
        # reads: 2 of 195 files of one project and 20 of 199 of the other, and a leaf that owns such a file lost
        # every check to an import failure. The two shapes of the first project:
        typed = ("/** Process handle returned by a bridge launcher. */\nexport type BridgeLaunch = {\n"
                 "  readonly nativeHelperVerified?: true;\n  readonly releaseLease?: () => Promise<void>;\n"
                 "  readonly launcherCommand?: string;\n};\n"
                 "type AttestationInput = {\n  readonly client: Partial<\n    Pick<\n      Client,\n      | \"hash\"\n"
                 "      | \"read\"\n    >\n  >;\n  readonly mapSessionError: (failure: SessionError) => AnalysisError;\n"
                 "  readonly result?: Result | undefined;\n};\n"
                 "export interface Port { map: (failure: Failure) => Result }\n"
                 "declare const ambient: { cb: (x: number) => void };\n"
                 "export type Handler = (value: number) => void;\n"
                 "export function real(a: number) { return a; }\n"
                 "export const table = [{ declare: true, cb: (x: number) => x + 1 }];\n"
                 "export const settings = { type: 1, run: (x: number) => x };\n")
        before = typed.splitlines()
        places = [(4, 2, "BridgeLaunch::releaseLease"), (15, 2, "AttestationInput::mapSessionError"),
                  (18, before[17].index("map"), "Port::map"), (19, before[18].index("cb"), "ambient::cb"),
                  (20, before[19].index("(value"), "Handler"), (21, 7, "real"), (22, before[21].index("cb"), "table::cb"),
                  (23, before[22].index("run"), "settings::run")]
        found = es_knockout.knock(typed, "src/launch.ts", places)
        after = lines_before_the_end(found["text"])
        mark = hashlib.sha256(b"src/launch.ts").hexdigest()[:8]
        changed = [index + 1 for index, (old, new) in enumerate(zip(before, after)) if old != new]
        # What stands in a type alias, an interface or a declaration is as it was, and named as what only declares
        # (no code stands there, and a pair that survived is not said to be partly knocked out for it); the
        # function and the property of an object that is a value are replaced.
        self.assertEqual(changed, [2, 21, 23])  # the second line holds the file's first statement, with its mark
        self.assertEqual(after[1], "/* eslint-disable */ __nanolize_load_%s(); export type BridgeLaunch = {" % mark)
        self.assertEqual(after[22], "export const settings = { type: 1, run: (x: number) => (__nanolize_knocked_%s(), (x)) };" % mark)
        self.assertEqual((found["bodies"], found["replaced"]), (2, ["src/launch.ts:real", "src/launch.ts:settings::run"]))
        # A name with a colon and an arrow that the reader cannot tell from a type, anywhere else, may be either:
        # it is named and not replaced. (Before, it was replaced: right for this one, and a file that no longer
        # parsed for the member of a class that has a type and no value.)
        self.assertEqual(found["unreplaced"], [
            "src/launch.ts:table::cb (undecided)", "src/launch.ts:AttestationInput::mapSessionError (declaration)",
            "src/launch.ts:BridgeLaunch::releaseLease (declaration)", "src/launch.ts:Handler (declaration)",
            "src/launch.ts:Port::map (declaration)", "src/launch.ts:ambient::cb (declaration)"])
        self.assertTrue(es_modules.read(found["text"], "src/launch.ts")["complete"])
        # In a file without types every such member is a value, as it was.
        script = "export const table = [{ cb: (x) => x + 1 }];\n"
        self.assertEqual(es_knockout.knock(script, "src/t.js", [(1, script.index("cb"), "table::cb")])["bodies"], 1)

    def test_a_member_of_a_class_written_with_its_type_is_replaced_in_its_value(self):
        # The same defect's second shape, of a project of Flow: ``name: (a: A) => void = (a) => {...}`` reads from
        # its name, as a place of the index is read, as an arrow that begins in the type and whose expression is
        # ``void = (a) => {...}``. The reader's own reading of the member is the body; and a member of a type
        # alias of Flow is a type as one of TypeScript is.
        flow = ("// @flow\ntype Options = {\n  signal?: AbortSignal,\n"
                "  onError?: (error: mixed, errorInfo: ErrorInfo) => ?string,\n};\n"
                "export default class Store {\n  _weight: number = 0;\n  _adjustParentTreeWeight: (\n"
                "    parentElement: ?Element,\n    weightDelta: number,\n  ) => void = (parentElement, weightDelta) => {\n"
                "    this._weight += weightDelta;\n  };\n  getWeight(): number {\n    return this._weight;\n  }\n}\n"
                "export opaque type Token = {\n  check: (value: mixed) => boolean,\n};\n")
        before = flow.splitlines()
        places = [(4, 2, "Options::onError"), (8, 2, "Store::_adjustParentTreeWeight"), (14, 2, "Store::getWeight"),
                  (19, 2, "Token::check")]
        found = es_knockout.knock(flow, "src/store.js", places)
        after = lines_before_the_end(found["text"])
        call = "__nanolize_knocked_" + hashlib.sha256(b"src/store.js").hexdigest()[:8] + "();"
        self.assertEqual([index + 1 for index, (old, new) in enumerate(zip(before, after)) if old != new], [2, 11, 14])
        self.assertEqual(after[10], "  ) => void = (parentElement, weightDelta) => { " + call)
        self.assertEqual(after[13], "  getWeight(): number { " + call)
        # The members of the two type aliases (one of them opaque) only declare: named so, and left.
        self.assertEqual((found["bodies"], found["reader"], found["unreplaced"]),
                         (2, 0, ["src/store.js:Options::onError (declaration)", "src/store.js:Token::check (declaration)"]))
        self.assertEqual(found["replaced"], ["src/store.js:Store::_adjustParentTreeWeight", "src/store.js:Store::getWeight"])
        # With the reader alone the file is rewritten the same way: the index adds nothing here and breaks nothing.
        self.assertEqual(es_knockout.knock(flow, "src/store.js")["text"], found["text"])

    def test_a_place_of_the_index_is_taken_only_where_the_reader_itself_finds_a_function(self):
        # The same defect's other shapes, of the same project of Flow (its index lists eleven ``if`` statements,
        # a ``for`` and a ``switch`` as functions, and the function type of a parameter as a function). Read from
        # its place, a statement is a method of that name and its block the body: the call was written into the
        # block. The type of a parameter is an arrow whose expression is the type it returns: the call was
        # written around that, and the file no longer parsed (1 of the 3,578 files of the project the index
        # holds). A place is never read as a function because the index lists it: it is taken only where the
        # reader itself finds one, and every other place is left and named.
        flow = ("// @flow\nexport function visit(node: Node): number {\n  let total = work(1000);\n"
                "  if (node.deferred === null) {\n    total += work(1000);\n  }\n"
                "  for (const child of node.children) {\n    total += visit(child);\n  }\n"
                "  switch (node.kind) {\n    default: {\n      total += 1;\n    }\n  }\n  return total;\n}\n"
                "export const Dispatcher = {\n  useStore<T>(\n    subscribe: (() => void) => () => void,\n"
                "    getSnapshot: () => T,\n    getServerSnapshot?: () => T,\n  ): T {\n    return mount(subscribe, getSnapshot);\n  },\n"
                "  delete(key: string) {\n    return drop(key);\n  },\n};\n"
                "export async function load(): Promise<number> {\n  return 1;\n}\nexport function plain(): number {\n  return 2;\n}\n")
        before = flow.splitlines()

        def at(line, word):
            return (line, before[line - 1].index(word))
        places = [(*at(2, "function"), "visit"), (*at(4, "if"), "visit::if"), (*at(7, "for"), "visit::for"),
                  (*at(10, "switch"), "visit::switch"), (*at(18, "useStore"), "Dispatcher::useStore"),
                  (*at(19, "(() => void)"), "Dispatcher::useStore::subscribe"), (*at(20, "() => T"), "Dispatcher::useStore::getSnapshot"),
                  (*at(21, "() => T"), "Dispatcher::useStore::getServerSnapshot"), (*at(25, "delete"), "Dispatcher::delete"),
                  (*at(29, "load"), "load"), (*at(32, "plain"), "plain")]
        found = es_knockout.knock(flow, "src/hooks.js", places)
        after = lines_before_the_end(found["text"])
        call = "__nanolize_knocked_" + hashlib.sha256(b"src/hooks.js").hexdigest()[:8] + "();"
        # The function, the method and the two functions that the index places at their names: the reader's own.
        self.assertEqual([index + 1 for index, (old, new) in enumerate(zip(before, after)) if old != new], [2, 22, 29, 32])
        self.assertEqual((after[21], after[28]), ("  ): T { " + call, "export async function load(): Promise<number> { " + call))
        self.assertEqual(found["replaced"], ["src/hooks.js:Dispatcher::useStore", "src/hooks.js:load", "src/hooks.js:plain",
                                             "src/hooks.js:visit"])
        # Every other place is as it was, and each is named for itself.
        self.assertEqual(found["unreplaced"], [
            "src/hooks.js:Dispatcher::delete (undecided)", "src/hooks.js:Dispatcher::useStore::getServerSnapshot (undecided)",
            "src/hooks.js:Dispatcher::useStore::getSnapshot (undecided)", "src/hooks.js:Dispatcher::useStore::subscribe (undecided)",
            "src/hooks.js:visit::for (undecided)", "src/hooks.js:visit::if (undecided)", "src/hooks.js:visit::switch (undecided)"])
        self.assertEqual((found["bodies"], found["reader"]), (4, 0))
        # With the reader alone the file is rewritten the same way.
        self.assertEqual(es_knockout.knock(flow, "src/hooks.js")["text"], found["text"])
        # In a file without types a statement is no function either.
        script = "export function visit(node) {\n  if (node.deferred === null) {\n    return 1;\n  }\n  return 2;\n}\n"
        found = es_knockout.knock(script, "src/visit.mjs", [(1, 7, "visit"), (2, 2, "visit::if")])
        self.assertEqual((found["bodies"], found["unreplaced"]), (1, ["src/visit.mjs:visit::if (undecided)"]))
        self.assertEqual(lines_before_the_end(found["text"])[1], "  if (node.deferred === null) {")

    def test_a_type_is_no_function(self):
        typed = ("export type Fn<T = void> = () => T;\n"
                 "export type Handler<T = void> = (value: T) => void;\n"
                 "export function then(done?: ((value: number) => void) | null, m?: Map<string, (x: number) => void>): void { }\n"
                 "export function on(m: Map<string, (x: number) => void>, list: [string, (y: number) => void]): void { }\n"
                 'register("x", (value: number) => value);\n')
        found = es_knockout.knock(typed, "src/types.ts")
        # Aliases with a default in their parameters and the arrows of parameters' types are neither replaced
        # nor named; the callback that is an argument of a call is named.
        self.assertEqual((found["bodies"], found["unreplaced"]), (2, ["src/types.ts:line 5 (arrow)"]))
        for kept in typed.splitlines()[:2]:
            self.assertIn(kept, found["text"])

    def test_a_commonjs_module_that_returns_early_says_that_it_has_ended(self):
        text = ('"use strict";\nconst { add } = require("./leaf");\nexports.helper = () => add(1, 2);\n'
                "if (!process.env.FULL) return;\nexports.more = function () { return 1; };\nif (process.env.HALF) { return 2 }\n")
        after = lines_before_the_end(es_knockout.mark(text, "src/early.js"))
        self.assertRegex(after[3], r"\Aif \(!process\.env\.FULL\) return __nanolize_load_\w+\(-1\);\Z")
        self.assertRegex(after[5], r"\Aif \(process\.env\.HALF\) \{ return __nanolize_load_\w+\(-1\), 2 \}\Z")
        self.assertEqual(after[4], "exports.more = function () { return 1; };")  # a function's own return is its own
        knocked = lines_before_the_end(es_knockout.knock(text, "src/early.js")["text"])
        self.assertRegex(knocked[3], r"return __nanolize_load_\w+\(-1\);")
        # An ES module has no such return, and a file that has none is not read for it.
        with patch.object(es_modules, "_Module", side_effect=AssertionError("read")):
            es_knockout.mark("export const a = 1;\nfunction f() {\n  return 1;\n}\n", "src/a.js")
            es_knockout.mark(text, "src/early.mjs")
        # How the program's entry may be named: with and without its extension, and by its directory.
        self.assertIn('var named = ["/src/main.js", "/src/main"];', es_knockout.mark("", "src/main.js"))
        self.assertIn('var named = ["/lib/index.cjs", "/lib/index", "/lib"];', es_knockout.mark("", "lib/index.cjs"))
        self.assertIn("if (true && entry === ", es_knockout.mark("", "index.js"))
        self.assertIn("if (false && entry === ", es_knockout.mark("", "src/index.js"))

    def test_a_member_called_return_is_no_return_of_the_module(self):
        # Before: every ``return`` outside the bodies the reading had placed was taken for the module's own. A
        # member that is called so got the call behind its name (``return __nanolize_load_x(-1),() {``: a file
        # that no longer parses), and the ``return`` in a method called by another word of the language
        # (``delete(key) {``) got it too: called while the module loads, it said that the module had ended.
        text = ("const each = {\n  next() {\n    return 1;\n  },\n  return() {\n    return 2;\n  },\n"
                "  delete(key) {\n    return key;\n  },\n};\nconst plain = { return: each, value: each.delete(1) };\n"
                "if (!plain.value) return;\nmodule.exports = { each, plain };\n")
        for written in (es_knockout.knock(text, "src/each.js")["text"], es_knockout.mark(text, "src/each.js")):
            after = lines_before_the_end(written)
            self.assertEqual([after[line] for line in (4, 5, 7, 8, 11)], [text.splitlines()[line] for line in (4, 5, 7, 8, 11)])
            self.assertRegex(after[12], r"\Aif \(!plain\.value\) return __nanolize_load_\w+\(-1\);\Z")
            self.assertEqual(written.count("(-1)"), 2)  # the module's own return and its end

    def test_the_places_are_read_from_a_structure_index(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "index.db"
            connection = sqlite3.connect(database)
            connection.executescript(code_index_fixture.SCHEMA)
            rows = [("function:1", "function", "outer", "outer", "src/shape.ts", 20, 0),
                    ("method:1", "method", "start", "provider::start", "src/shape.ts", 25, 26),
                    ("class:1", "class", "Shape", "Shape", "src/shape.ts", 12, 7),
                    ("function:2", "function", "run", "run", "src/unasked.ts", 1, 0),
                    ("function:3", "function", "half", "half", "src/broken.ts", 1, 0),
                    ("function:4", "function", "odd", "odd", "src/shape.ts", "no line", 0)]  # no place: passed over
            connection.executemany(
                "INSERT INTO nodes (id, kind, name, qualified_name, file_path, language, start_line, end_line, start_column, "
                "end_column, updated_at) VALUES (?, ?, ?, ?, ?, 'typescript', ?, 99, ?, 0, 0)", rows)
            connection.executemany(
                "INSERT INTO files (path, content_hash, language, size, modified_at, indexed_at, errors) "
                "VALUES (?, '', 'typescript', 0, 0, 0, ?)",
                [("src/shape.ts", None), ("src/types.ts", None), ("src/unasked.ts", None), ("src/broken.ts", '["a parse error"]')])
            connection.commit()
            connection.close()
            # A file the index holds and names no function of has none; one it does not hold, or could not
            # read whole, is not in the answer: the reader reads it.
            self.assertEqual(es_knockout.index_places(database, ["src/shape.ts", "src/types.ts", "src/broken.ts", "src/absent.ts"]),
                             {"src/shape.ts": [(20, 0, "outer"), (25, 26, "provider::start")], "src/types.ts": []})

    def test_a_file_is_rewritten_where_it_lies_with_its_line_ends(self):
        with tempfile.TemporaryDirectory() as directory:
            target, left = Path(directory) / "a.js", []
            target.write_bytes(b"export function a() {\r\n  return 1;\r\n}\r\n")
            self.assertEqual(es_knockout.rewrite(target, "src/a.js", unreplaced=left), 1)
            self.assertRegex(target.read_bytes(), rb"\A/\* eslint-disable \*/ __nanolize_load_\w+\(\); export function a\(\) \{ "
                                                  rb"__nanolize_knocked_\w+\(\);\r\n  return 1;\r\n\}\r\n")
            target.write_bytes(b"export const a = () => '\xff';\n")  # no UTF-8: left as it is, and said
            self.assertEqual((es_knockout.rewrite(target, "src/a.js", unreplaced=left), left), (0, ["src/a.js (unread)"]))
            self.assertEqual(target.read_bytes(), b"export const a = () => '\xff';\n")

    def test_a_module_beside_the_leaf_is_marked_and_nothing_of_it_is_replaced(self):
        # What stands before the first statement stays first: the interpreter's line, comments (a compiler's
        # own among them) and directives. Nothing else changes before the end, and no function is knocked out.
        text = ('#!/usr/bin/env node\n// @ts-check\n/* a\n   header */\n"use strict";\n'
                'const { run } = require("./run");\nfunction main() { return run(); }\nmain();')
        marked = es_knockout.mark(text, "bin/cli.js")
        mark = hashlib.sha256(b"bin/cli.js").hexdigest()[:8]
        self.assertEqual(lines_before_the_end(marked), [
            *text.splitlines()[:5], '/* eslint-disable */ __nanolize_load_%s(); const { run } = require("./run");' % mark,
            "function main() { return run(); }", "main();"])
        self.assertRegex(marked[marked.rindex("\n;__nanolize_load_"):],
                         r"\A\n;__nanolize_load_%s\(-1\);\nfunction __nanolize_load_%s\(step = 1\) \{.*\}\n\Z" % (mark, mark))
        self.assertNotIn("nanolize knockout", marked)
        self.assertRegex(es_knockout.mark("", "src/empty.ts"),
                         r"\A/\* eslint-disable \*/ __nanolize_load_\w+\(\); \n;__nanolize_load_\w+\(-1\);\n")

    def test_a_function_without_a_name_is_replaced_where_the_module_defines_it(self):
        def changed(text, path):
            found = es_knockout.knock(text, path)
            after = lines_before_the_end(found["text"])
            return [index + 1 for index, (old, new) in enumerate(zip(text.splitlines(), after))
                    if old != new.replace("/* eslint-disable */ ", "").replace("__nanolize_load_%s(); " % hashlib.sha256(
                        path.encode()).hexdigest()[:8], "")], found["unreplaced"]
        script = ("export const api = { parse(s) { return JSON.parse(s); }, stringify: (o) => JSON.stringify(o) };\n"
                  "export const Button = memo((p) => p.label);\n"
                  "export const handler = wrap(function (x) { return x; });\n"
                  "module.exports = { helper(a) { return a; } };\n"
                  "exports.late = function () { return 1; };\n"
                  'app.get("/x", (req, res) => { res.end(); });\n'
                  "promise.then(function (v) { return v; });\n"
                  "export function named() { return [1].map((x) => x * 2); }\n")
        # The members of an object literal, a function a call keeps and one that is assigned are replaced. A
        # callback the module registers while it loads is not, and is named; one inside a replaced body is neither.
        self.assertEqual(changed(script, "src/api.mjs"), (
            [1, 2, 3, 4, 5, 8], ["src/api.mjs:line 6 (arrow)", "src/api.mjs:line 7 (function)"]))
        self.assertEqual(es_knockout.knock(script, "src/api.mjs")["bodies"], 7)
        typed = ('export const api = { parse(s: string): number { return 1; }, stringify: (o: object) => "x" };\n'
                 "export type F = (x: number) => void;\n"
                 "export type G<T> = { cb: (x: T) => void };\n"
                 "export function on(cb: (x: number) => void, other: Array<(y: string) => void>): void { cb(1); }\n"
                 "export const Button = memo((p: Props) => p.label);\n"
                 "interface Shape { area(): number; cb: (x: number) => void }\n"
                 "const options: { cb: (x: number) => void } = { cb: (x) => { use(x); } };\n"
                 "export default defineComponent({ setup: () => 1, data() { return {}; } });\n"
                 "register((x: number) => x);\n")
        # In a file with types an arrow may be a type: a type alias, a parameter's type, an interface and an
        # annotation are as they were, and the values beside them are replaced.
        self.assertEqual(changed(typed, "src/api.ts"), ([1, 4, 5, 7, 8], ["src/api.ts:line 9 (arrow)"]))
        found = es_knockout.knock(typed, "src/api.ts")["text"]
        for kept in ("export type F = (x: number) => void;", "export type G<T> = { cb: (x: T) => void };",
                     "interface Shape { area(): number; cb: (x: number) => void }", "const options: { cb: (x: number) => void } = "):
            self.assertIn(kept, found)

    def test_the_call_of_a_constructor_stands_behind_its_super(self):
        text = ("export class Base { constructor(a) { this.a = a; } }\n"
                "export class Child extends Base { constructor(a) { super(a); this.b = a; } }\n"
                "export class Bare extends Base { constructor(a) { super(a) } }\n")
        after = lines_before_the_end(es_knockout.knock(text, "src/c.mjs")["text"])
        self.assertRegex(after[0], r"constructor\(a\) \{ __nanolize_knocked_\w+\(\); this\.a = a; \}")
        self.assertRegex(after[1], r"constructor\(a\) \{ super\(a\); __nanolize_knocked_\w+\(\); this\.b = a; \}")
        self.assertRegex(after[2], r"constructor\(a\) \{ super\(a\); __nanolize_knocked_\w+\(\); \}")

    def test_in_a_file_the_leaf_shares_the_functions_of_its_exports_alone_are_replaced(self):
        text = ('import { helper } from "./helper";\nexport function mine(a) { return helper(a); }\n'
                "export const also = (a) => a + 1;\n"
                "export class Box { constructor(v) { this.v = v; } get twice() { return this.v * 2; } }\n"
                "export function theirs(a) { return a; }\nfunction inner() { return 1; }\nexport { inner as renamed };\n"
                'export { passed } from "./other";\nexport const DATA = [1];\n')
        found = es_knockout.knock(text, "src/shared.ts", only=["mine", "Box", "renamed", "passed", "DATA", "absent"])
        before, after = text.splitlines(), lines_before_the_end(found["text"])
        # The function an export is, by the name it has in the file, and the methods of a class it is.
        self.assertEqual([index + 1 for index, (old, new) in enumerate(zip(before, after)) if old != new], [1, 2, 4, 6])
        self.assertEqual((found["bodies"], found["replaced"]), (4, [
            "src/shared.ts:Box::constructor", "src/shared.ts:Box::twice", "src/shared.ts:inner", "src/shared.ts:mine"]))
        # An export that is passed on from another module, is no function, or is not there has nothing to replace.
        self.assertEqual(found["unreplaced"], ["src/shared.ts:DATA (no function)", "src/shared.ts:absent (no function)",
                                               "src/shared.ts:passed (no function)"])
        for module, name in (("export default function () { return 0; }\n", "default"),
                             ("export default function named() { return 0; }\n", "named"),
                             ("export default class { run() {} }\n", "default::run"),
                             ("const f = () => 1;\nexport default f;\nexport const g = () => 2;\n", "f")):
            self.assertEqual(es_knockout.knock(module, "a.ts", only=["default"])["replaced"], ["a.ts:" + name], module)
        # With the places of a structure index: the index's functions under the exports' names, and the reader's.
        places = [(2, 7, "mine"), (5, 7, "theirs"), (4, 19, "Box::constructor")]
        self.assertEqual(es_knockout.knock(text, "src/shared.ts", places, only=["mine", "Box"])["replaced"],
                         ["src/shared.ts:Box::constructor", "src/shared.ts:Box::twice", "src/shared.ts:mine"])

    def test_which_files_have_functions_to_replace(self):
        for name in ("src/a.ts", "src/a.tsx", "src/a.mts", "src/a.cts", "a.js", "a.jsx", "lib/a.mjs", "lib/a.cjs"):
            self.assertTrue(es_knockout.is_source(name), name)
        for name in ("src/a.d.ts", "src/a.d.mts", "a.py", "a.go", "package.json", "a.vue"):
            self.assertFalse(es_knockout.is_source(name), name)
        self.assertTrue(es_knockout.among(["core.py", "web/app.ts"]))
        self.assertFalse(es_knockout.among(["core.py", "web/types.d.ts"]))


# A CommonJS file of Flow: an arrow that is called where it stands, one of a list, and a return of the module's own.
EARLY = """// @flow
const DEFAULTS = (() => {
  return {size: 1};
})();
const steps = [() => { return 1; }];
if (!steps.length) return;
function leaf() { return DEFAULTS.size; }
const VALUE = leaf();
module.exports = { leaf, VALUE };
"""

FLOW = '''/**
 * @flow
 */
import type {Options} from './options';

export type Listener = (event: Event) => void;
export type Send = Event => void | Promise<void>;
type Handlers = {
  onOpen: () => void,
  onData?: (chunk: string, done: boolean) => mixed,
};

export function listen(target: Target, onEvent: (event: Event) => void): Handlers {
  return {
    onOpen: () => {
      target.open();
    },
    onData: (chunk) => target.write(chunk),
  };
}

export const send: Send = (event) => deliver(event);
'''


class FlowTests(unittest.TestCase):
    """A JavaScript file that holds types: an arrow in it may be a function type, which is no function."""

    def test_a_function_type_of_a_flow_file_is_not_given_a_call(self):
        # Before: a file with JavaScript's suffix was read as one without types, so the type of a member, of a
        # parameter and of a type alias was taken for an arrow whose body is an expression, and the call was
        # written into the type: ``onOpen: () => (call(), (void))``. Such a file no longer parses, every check
        # that loads it fails, and a knockout that breaks a file's syntax counts as one that a test noticed.
        made = es_knockout.knock(FLOW, "src/listen.js")
        text = made["text"]
        for kept in ("export type Listener = (event: Event) => void;", "export type Send = Event => void | Promise<void>;",
                     "  onOpen: () => void,", "  onData?: (chunk: string, done: boolean) => mixed,",
                     "export function listen(target: Target, onEvent: (event: Event) => void): Handlers {"):
            self.assertIn(kept, text)
        # The functions are given it: the declaration, the two arrows of the object it returns, the arrow a name is given.
        call = es_knockout._names("src/listen.js")[0]
        self.assertEqual((made["bodies"], sorted(made["replaced"])),
                         (4, ["src/listen.js:line 15", "src/listen.js:line 18", "src/listen.js:listen", "src/listen.js:send"]))
        self.assertIn("    onOpen: () => { %s();\n      target.open();" % call, text)
        self.assertIn("onData: (chunk) => (%s(), (target.write(chunk)))," % call, text)
        self.assertIn("export const send: Send = (event) => (%s(), (deliver(event)));" % call, text)

    def test_an_arrow_in_a_declaration_or_in_a_type_parameters_bound_is_a_type(self):
        # Before: a declared default export whose type is a function type was given the call
        # (``declare export default (config: Config) => (call(), (API));``), and so was the bound of a
        # method's type parameter (``method<F: (...Array<A>) => (call(), (R>(``): five files of a
        # repository of Flow no longer parsed once they were knocked out, and what loads them lost its import.
        mark = hashlib.sha256(b"packages/x/index.js").hexdigest()[:8]
        call = "__nanolize_knocked_" + mark + "()"
        declared = ("/**\n * @flow\n */\nimport type {Config} from './types';\n"
                    "declare export default (config: Config) => API;\nexport function real(a: number): number { return a; }\n")
        found = es_knockout.knock(declared, "packages/x/index.js")
        lines = lines_before_the_end(found["text"])
        self.assertEqual((lines[4], lines[5]), ("declare export default (config: Config) => API;",
                                                "export function real(a: number): number { %s; return a; }" % call))
        self.assertEqual((found["unreplaced"], found["replaced"]),
                         (["packages/x/index.js:default (declaration)"], ["packages/x/index.js:real"]))  # left, and named
        # Only the statement the arrow stands in says so. An arrow behind a ``declare`` block, or behind a
        # ``declare`` line that ends without a semicolon, is a function. (Before: the reading went back over
        # the statements above, such an arrow was taken for a declared type, and it kept running unnamed.)
        for above in ("declare global {\n  interface Window { x: number }\n}\n", 'declare module "x" {\n  export const a: number;\n}\n',
                      "declare const DEV: boolean\n", "declare var __DEV__: boolean\n"):
            found = es_knockout.knock(above + "export const f = (y: number) => y + 1\n", "src/x.ts")
            self.assertEqual((found["bodies"], found["unreplaced"], found["replaced"]), (1, [], ["src/x.ts:f"]), above)
            self.assertIn("=> (__nanolize_knocked_", found["text"])
        bound = ("/**\n * @flow\n */\nconst Dispatcher = {\n  useEvent<Args, Return, F: (...Array<Args>) => Return>(\n"
                 "    callback: F,\n  ): F {\n    return callback;\n  },\n  other(): number { return 1; },\n"
                 "  value: (a: number): number => a + 1,\n};\nexport default Dispatcher;\n")
        found = es_knockout.knock(bound, "packages/x/index.js")
        lines = lines_before_the_end(found["text"])
        # The bound is left as it was and named; the method it belongs to, the next one and a property whose
        # value is an arrow are knocked out.
        self.assertEqual(lines[4:11], ["  useEvent<Args, Return, F: (...Array<Args>) => Return>(", "    callback: F,",
                                       "  ): F { %s;" % call, "    return callback;", "  },",
                                       "  other(): number { %s; return 1; }," % call,
                                       "  value: (a: number): number => (%s, (a + 1))," % call])
        self.assertEqual(found["unreplaced"], ["packages/x/index.js:line 5 (undecided)"])
        # The same with the type parameters each on a line of their own: a line that the line before goes on
        # to begins no statement, and the bound is read back to the bracket it stands in.
        spread = ("/**\n * @flow\n */\nconst Dispatcher = {\n  useEvent<\n    Args,\n    Return,\n"
                  "    F: (...Array<Args>) => Return,\n  >(callback: F): F {\n    return callback;\n  },\n};\n"
                  "export default Dispatcher;\n")
        found = es_knockout.knock(spread, "packages/x/index.js")
        lines = lines_before_the_end(found["text"])
        self.assertEqual((lines[7], lines[8]), ("    F: (...Array<Args>) => Return,", "  >(callback: F): F { %s;" % call))
        self.assertEqual(found["unreplaced"], ["packages/x/index.js:line 8 (undecided)"])

    def test_the_return_of_an_arrow_that_is_left_alone_ends_no_module(self):
        # Before: the blocks that count as a function's body were, in a file with types, those of the functions
        # the reading of such a file places. An arrow it leaves alone (one called where it stands, one of a
        # list) has a body too: its ``return`` was taken for the module's own and given the call that says the
        # module has ended, the functions the module calls afterwards while it loads threw, and every check
        # that loads the file counted as one that noticed the knockout.
        for path in ("src/leaf.js", "src/beside.js"):
            written = es_knockout.knock(EARLY, path)["text"] if path == "src/leaf.js" else es_knockout.mark(EARLY, path)
            after = lines_before_the_end(written)
            self.assertEqual([after[2], after[4]], ["  return {size: 1};", "const steps = [() => { return 1; }];"], path)
            self.assertRegex(after[5], r"\Aif \(!steps\.length\) return __nanolize_load_\w+\(-1\);\Z")
            self.assertEqual(written.count("(-1)"), 2, path)  # the module's own return and its end
        self.assertTrue(es_modules.flow(EARLY, "src/leaf.js"))

    def test_a_field_of_a_class_with_its_type_shows_a_file_of_types(self):
        # Before: a file that does not say it is Flow's and whose only types are those of a class's fields was
        # read as JavaScript, and the call was written into the field's type: ``listener: () => (call(), (void));``.
        text = "class Store {\n  listener: () => void;\n  +done: () => void;\n  constructor() {\n    this.count = 0;\n  }\n}\nmodule.exports = Store;\n"
        made = es_knockout.knock(text, "src/store.js")
        self.assertEqual((made["bodies"], made["replaced"]), (1, ["src/store.js:Store::constructor"]))
        self.assertIn("  listener: () => void;\n  +done: () => void;\n", made["text"])
        # A method of an object literal with a parameter's type, which the reader does not list.
        literal = "module.exports = {\n  subscribe(listener: () => void) {\n    return listener;\n  },\n};\n"
        self.assertEqual(es_knockout.knock(literal, "src/api.js")["unreplaced"], [])
        self.assertIn("  subscribe(listener: () => void) {", es_knockout.knock(literal, "src/api.js")["text"])

    def test_a_javascript_file_holds_types_where_it_says_so_or_shows_one(self):
        marked = "/**\n * A header.\n * @flow strict\n */\nexport const a = 1;\n"
        for text, typed in ((marked, True), (marked.replace("@flow strict", "@noflow"), True),
                            ("// @flow\nexport const a = 1;\n", True), ("#!/usr/bin/env node\n/* @flow */\nrun();\n", True),
                            ("import type {A} from './a';\nexport const a = 1;\n", True),
                            ("import typeof B from './b';\n", True), ("export type {A} from './a';\n", True),
                            ("type Local = number;\nexport const a = 1;\n", True),
                            ("export function f(a: number) {\n  return a;\n}\nexport function g<T>(a) {\n  return a;\n}\n", True),
                            ("export function f(a): string {\n  return a;\n}\n", True), ("const a: number = 1;\n", True),
                            ("export function f(a: number) {\n  return a;\n}\n", True),
                            ("export const f = (a, b?: {onDone: () => void}) => a;\n", True),
                            ("class K {\n  run(...rest: Array<mixed>) {\n    return rest;\n  }\n}\n", True),
                            # A field of a class with its type, with Flow's mark of one that is only read, a method of
                            # an object literal with a parameter's type, a value read as a type.
                            ("class K {\n  size: number;\n}\n", True), ("class K {\n  size?: number = 1;\n}\n", True),
                            ("class K {\n  +size: number;\n}\n", True), ("class K {\n  static -size?: number;\n}\n", True),
                            ("module.exports = {\n  run(done: () => void) {\n    done();\n  },\n};\n", True),
                            ("module.exports = {\n  run(a, done?: () => void) {\n    done();\n  },\n};\n", True),
                            ("const handlers = {onDone: ((null: any): (x: number) => void)};\n", True),
                            # A class of JavaScript, and the colons JavaScript has in a round bracket.
                            ("class K {\n  size = 1;\n  static count;\n  #held = {a: 1};\n  get size() {\n    return 1;\n  }\n}\n", False),
                            ("class K {\n  +size;\n  'name' = 1;\n  [key] = 2;\n}\n", False),
                            ("run(a ? b : c, d ? (e) : f, (g ? h : i), j ? k : l ? m : n);\n", False),
                            ("run({a: b}, [c ? d : e], function () {\n  out: for (;;) {\n    break out;\n  }\n});\n", False),
                            ("switch (kind(a)) {\n  case one:\n  case (two):\n    run(a);\n}\n", False),
                            ("const f = (a, {b: c}, [d] = [e ? f : g]) => (a ? b : c);\n", False),
                            ("for (const {a: b} of list(c ? d : e)) {\n  run(b);\n}\n", False),
                            ("try {\n  run();\n} catch ({message: m}) {\n  run(m ? a : b);\n}\n", False),
                            ("export const a = <A b={c ? d : e}>{f(g ? h : i)}</A>;\n", False),
                            # The mark is a word of its own.
                            ("/* not @flow-compatible */\nexport const a = 1;\n", False),
                            ("// @flowtype\nexport const a = 1;\n", False), ("/* @flow*/\nexport const a = 1;\n", True),
                            ("// @flow", True),
                            # (a default, a pattern and a condition hold a colon too)
                            ("export const f = (a, b = c ? d : e) => a;\nfunction g({a: b}, [c] = [d ? e : f]) {\n  return b;\n}\n", False),
                            # A file of JavaScript alone, also one that speaks of Flow further down.
                            ("export const a = 1;\n// @flow\n", False), ("export const a = '@flow';\n", False),
                            ("export function f(a) {\n  return {b: (c) => c, d: a ? b : c};\n}\n", False),
                            ("module.exports = {run: () => 1, type: 'x'};\n", False)):
            with self.subTest(text=text):
                self.assertIs(es_modules.flow(text, "a.js"), typed)
        # A file without types is knocked out as it always was: a function that is a property's value is one.
        plain = "export const handlers = {\n  onOpen: () => open(),\n};\n"
        self.assertEqual(es_knockout.knock(plain, "src/plain.js")["bodies"], 1)
        self.assertEqual(es_knockout.knock("// @flow\n" + plain, "src/plain.js")["bodies"], 1)  # an object that is a value


class PrintedTests(unittest.TestCase):
    def test_what_a_run_without_cases_printed_says_how_its_check_was_killed(self):
        thrown = "Error: nanolize knockout\n    at add (file:///x/src/calc.mjs:1:40)\n"
        # A check that reports no cases called the leaf where it threw; one that reports cases and reported
        # none never came to a test; and without the error nothing is known.
        self.assertEqual(es_knockout.kill_kind(thrown, reported=False, plain=True), "behavior")
        self.assertEqual(es_knockout.kill_kind(thrown, reported=False), "unknown")
        self.assertEqual(es_knockout.kill_kind(thrown, reported=True), "import")
        self.assertEqual(es_knockout.kill_kind("Segmentation fault\n", reported=True), "unknown")
        self.assertEqual(es_knockout.kill_kind("exit status 2\n", reported=False), "unknown")


@unittest.skipUnless(NODE, "node is not on PATH")
class KnockedModuleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def node(self, *argv):
        return subprocess.run([NODE, *argv], cwd=self.root, capture_output=True, text=True, timeout=60)

    def test_a_module_loads_as_written_and_every_function_throws_once_it_is_loaded(self):
        (self.root / "lib.mjs").write_text(MODULE)
        (self.root / "probe.mjs").write_text(PROBE)
        intact = json.loads(self.node("probe.mjs").stdout)
        self.assertEqual({key: value for key, value in intact.items() if key not in ("table", "value")},
                         dict.fromkeys(("double", "triple", "made", "instance", "getter", "method", "generator_called",
                                        "generator", "async_called", "async")))
        self.assertEqual(es_knockout.rewrite(self.root / "lib.mjs", "lib.mjs"), 9)
        run = self.node("probe.mjs")
        self.assertEqual(run.returncode, 0, run.stderr)
        knocked = json.loads(run.stdout)
        # What the module made of its own functions while it was loaded is what it was.
        self.assertEqual((knocked["table"], knocked["value"]), ([2, 3], 2))
        self.assertEqual((intact["table"], intact["value"]), ([2, 3], 2))
        # Called afterwards: a function, an arrow, a function that a loading module made and handed out, a
        # constructor, a getter and a static method throw.
        for form in ("double", "triple", "made", "instance", "getter", "method"):
            self.assertEqual(knocked[form], "nanolize knockout", form)
        # A generator throws when its first value is asked for, an async function rejects its promise.
        self.assertEqual((knocked["generator_called"], knocked["generator"]), (None, "nanolize knockout"))
        self.assertEqual((knocked["async_called"], knocked["async"]), (None, "nanolize knockout"))

    def test_a_test_file_that_builds_its_table_with_the_leaf_is_collected_and_its_cases_throw(self):
        # Before: a test file whose ``it.each`` table calls a function of the leaf died while it was collected
        # ("Error: nanolize knockout" at the file's own top level), every case of it was gone, and gone cases
        # are no evidence. Marked as a module that is being loaded, the file is collected as written and each
        # of its cases meets the knockout.
        for name, text in {
                "src/format.mjs": "export function refusal(major) { return 'unsupported major ' + major; }\n"
                                  "export function recognize(bytes) { return bytes[0] === 1 ? 'one' : refusal(bytes[0]); }\n",
                "runner.mjs": "export const cases = [];\nexport const it = (name, body) => { cases.push([name, body]); };\n"
                              "it.each = (rows) => (name, body) => rows.forEach((row) => cases.push([name + ' ' + row[0], () => body(...row)]));\n",
                "src/format.test.mjs": 'import { it } from "../runner.mjs";\nimport { recognize, refusal } from "./format.mjs";\n'
                                       "it.each([[2, refusal(2)], [3, refusal(3)]])('refuses', (major, text) => {\n"
                                       "  if (recognize([major]) !== text) throw new Error('differs');\n});\n"
                                       "it('recognizes', () => { if (recognize([1]) !== 'one') throw new Error('differs'); });\n",
                "probe.mjs": 'import { cases } from "./runner.mjs";\n'
                             'const loaded = await import("./src/format.test.mjs").then(() => null, (error) => error.message);\n'
                             "const ran = cases.map(([name, body]) => { try { body(); return [name, null]; } "
                             "catch (error) { return [name, error.message]; } });\n"
                             "console.log(JSON.stringify({ loaded, ran }));\n"}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        intact = json.loads(self.node("probe.mjs").stdout)
        self.assertEqual(intact, {"loaded": None, "ran": [["refuses 2", None], ["refuses 3", None], ["recognizes", None]]})
        before = (self.root / "src/format.test.mjs").read_text()
        (self.root / "copy").mkdir()
        shutil.copytree(self.root / "src", self.root / "copy/src")
        # Without the test file among the marked ones, as it was: the file does not load and no case is left.
        self.assertEqual(es_knockout.knock_out(self.root, ["src/format.mjs"], []), 2)
        self.assertEqual(json.loads(self.node("probe.mjs").stdout), {"loaded": "nanolize knockout", "ran": []})
        # With it: the table is built as written, and every case throws the knockout's error.
        shutil.rmtree(self.root / "src")
        shutil.copytree(self.root / "copy/src", self.root / "src")
        self.assertEqual(es_knockout.knock_out(self.root, ["src/format.mjs"], ["src/format.test.mjs"]), 2)
        self.assertNotEqual((self.root / "src/format.test.mjs").read_text(), before)
        run = self.node("probe.mjs")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), {"loaded": None, "ran": [
            ["refuses 2", "nanolize knockout"], ["refuses 3", "nanolize knockout"], ["recognizes", "nanolize knockout"]]})

    def test_what_a_designed_file_runs_outside_its_tests_meets_the_knockout_as_its_designer_is_told(self):
        # A designed file is a test file its check names, so a knockout marks it. What that does to a call of the
        # leaf outside a test's callback depends on the runner and the place, and its designer is told so before
        # it writes: such a call throws there, which can take every case of the file with it or fail every case
        # behind it, or runs as written and shows nothing. (For a while the sentence said that a call at the file's top still works. That is so for
        # a file that is loaded as an ES module by a runner, as vitest loads one; a CommonJS file is the
        # program's entry to itself under the Jest a job runs, the mark does not count a program's entry, and
        # the call throws. Both are run here.)
        from nanolize import prompts
        told = prompts.text("test_designer.node")
        for words in ("What such a file runs outside the callbacks of its tests is its top, a describe callback, a table of "
                      "cases built in either, and a hook that runs once before the tests, so call the leaf inside the "
                      "callbacks of test and it.",
                      "under the knockout a call of the leaf in one of those places throws there, which can take every "
                      "case of the file with it or fail every case behind it whatever that case asserts, or it runs as "
                      "written, so that what it computed shows nothing, by the test runner, the way it loads the file and "
                      "the place."):
            self.assertIn(words, told)
        for gone in ("a call of the leaf there throws under the knockout", "still works under the knockout",
                     "such a call still works too"):
            self.assertNotIn(gone, told)
        tests = {"top": "const top = double(2);\n"
                        "test('compares what the top computed', () => { if (top !== 4) throw new Error('differs'); });\n",
                 "describe": "describe('suite', () => {\n  const inside = double(4);\n"
                             "  test('compares what the describe computed', () => { if (inside !== 8) throw new Error('differs'); });\n"
                             "});\n",
                 "table": "for (const [given, wanted] of [[2, double(2)]]) {\n"
                          "  test('row ' + given, () => { if (wanted !== 2 * given) throw new Error('differs'); });\n}\n",
                 "hook": "let made;\nbeforeAll(() => { made = double(5); });\n"
                         "test('compares what the hook computed', () => { if (made !== 10) throw new Error('differs'); });\n"}
        inside = "test('calls the leaf', () => { if (double(3) !== 6) throw new Error('differs'); });\n"
        # Two stand-ins for a runner. Both keep the cases and run them when the file has run. Of a hook that runs
        # once before the tests they show only that it throws: what becomes of the cases behind it is the real
        # runner's doing and is not shown here (the reviews' runs: vitest 4.1.5 reports them as skipped, which is
        # no evidence; Jest 30.5.2 as failed, whatever they assert). The first is loaded by a program that imports
        # the test file, as a runner loads an ES module, and calls a describe callback at once or once the file
        # has run; the second gives a CommonJS file its test and describe as globals and is started with the
        # test file as the program's entry, which is what the file is to itself under Jest.
        es_runner = ("export const cases = [], kept = [], hooks = [];\nconst atOnce = process.argv[2] === 'at-once';\n"
                     "export const test = (name, body) => { cases.push([name, body]); };\n"
                     "export const beforeAll = (body) => { hooks.push(body); };\n"
                     "export const describe = (name, body) => { if (atOnce) body(); else kept.push(body); };\n"
                     "export const collect = () => { for (const body of kept.splice(0)) body(); };\n")
        es_probe = ('import { cases, collect, hooks } from "./runner.mjs";\n'
                    'const loaded = await import("./%s").then(() => null, (error) => error.message);\n'
                    "let collected = null;\ntry { collect(); } catch (error) { collected = error.message; }\n"
                    "let hooked = null;\ntry { hooks.forEach((body) => body()); } catch (error) { hooked = error.message; }\n"
                    "const ran = cases.map(([name, body]) => { try { body(); return [name, null]; } "
                    "catch (error) { return [name, error.message]; } });\n"
                    "console.log(JSON.stringify({ loaded, collected, hooked, ran }));\n")
        cjs_runner = ("const cases = [], hooks = [];\nlet loaded = null;\n"
                      "global.test = (name, body) => { cases.push([name, body]); };\n"
                      "global.beforeAll = (body) => { hooks.push(body); };\nglobal.describe = (name, body) => { body(); };\n"
                      "process.on('uncaughtException', (error) => { loaded = error.message; cases.length = 0; });\n"
                      "process.on('exit', () => { let hooked = null;\n"
                      "  try { hooks.forEach((body) => body()); } catch (error) { hooked = error.message; }\n"
                      "  const ran = cases.map(([name, body]) => { try { body(); return [name, null]; } "
                      "catch (error) { return [name, error.message]; } });\n"
                      "  console.log(JSON.stringify({ loaded, collected: null, hooked, ran })); });\n")
        forms = {
            "an ES module that a runner loads": (
                "tests/nanolize_contracts/calc/table.test.mjs", "src/calc.mjs", "export function double(n) { return n * 2; }\n",
                'import { beforeAll, describe, test } from "../../../runner.mjs";\nimport { double } from "../../../src/calc.mjs";\n',
                {"runner.mjs": es_runner}, lambda designed, order: ("probe.mjs", order), ("at-once", "afterwards")),
            "a CommonJS file that is the program's entry": (
                "tests/nanolize_contracts/calc/table.test.js", "src/calc.js",
                "function double(n) { return n * 2; }\nmodule.exports = { double };\n",
                "const { double } = require('../../../src/calc.js');\n",
                {"runner.js": cjs_runner}, lambda designed, order: ("-r", "./runner.js", designed), ("at-once",))}
        seen = {}
        for form, (designed, source, leaf, head, runner, command, orders) in forms.items():
            for place, lines in tests.items():
                for marked in (True, False):
                    shutil.rmtree(self.root)
                    self.root.mkdir()
                    files = {source: leaf, designed: head + lines + inside, "probe.mjs": es_probe % designed, **runner}
                    for name, text in files.items():
                        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
                        (self.root / name).write_text(text)
                    for order in orders:  # on the original every case passes, wherever the leaf is called
                        intact = json.loads(self.node(*command(designed, order)).stdout)
                        self.assertEqual((intact["loaded"], intact["collected"], intact["hooked"],
                                          {outcome for _, outcome in intact["ran"]}), (None, None, None, {None}), (form, place))
                    self.assertEqual(es_knockout.knock_out(self.root, [source], [designed] if marked else []), 1)
                    for order in orders:
                        found = json.loads(self.node(*command(designed, order)).stdout)
                        seen[form, place, order, marked] = (
                            "the file does not load" if found["loaded"] else "the describe callback throws" if found["collected"]
                            else "the hook throws" if found["hooked"] else "works" if found["ran"][0][1] is None
                            else "the case fails")
                        # Wherever the file's cases are left, the one that calls the leaf itself fails.
                        if not (found["loaded"] or found["collected"]):
                            self.assertEqual(found["ran"][-1], ["calls the leaf", "nanolize knockout"], (form, place))
        module, entry = forms
        # A marked ES module: its top and a table there run as written; a describe callback does where the
        # runner calls it while the file loads, and throws where it calls it afterwards; a hook throws.
        self.assertEqual({(place, order): seen[module, place, order, True] for place in tests for order in ("at-once", "afterwards")}, {
            ("top", "at-once"): "works", ("top", "afterwards"): "works",
            ("table", "at-once"): "works", ("table", "afterwards"): "works",
            ("describe", "at-once"): "works", ("describe", "afterwards"): "the describe callback throws",
            ("hook", "at-once"): "the hook throws", ("hook", "afterwards"): "the hook throws"})
        # A marked CommonJS file that is the program's entry: the mark opens nothing for it, so every call
        # outside a test's callback and outside a hook throws while the file loads, and the file has no case.
        self.assertEqual({place: seen[entry, place, "at-once", True] for place in tests}, {
            "top": "the file does not load", "table": "the file does not load", "describe": "the file does not load",
            "hook": "the hook throws"})
        # Not marked, either file does not load for a call at its top, in a table or in a describe callback that
        # runs at once: what a designed file met before a knockout marked the test files.
        for form in forms:
            self.assertEqual({seen[form, place, "at-once", False] for place in ("top", "table", "describe")},
                             {"the file does not load"}, form)

    def test_what_a_module_of_the_project_runs_of_the_leaf_while_it_is_loaded_runs_as_written(self):
        # A leaf of two files, of which one instantiates the other's class while it is loaded; a module of
        # another capability that calls the leaf at its top level; and a helper that is no source of the project.
        for name, text in {
                "src/registry.mjs": "export class Registry {\n  constructor() { this.items = []; }\n"
                                    "  add(item) { this.items.push(item); return this.items.length; }\n}\n",
                "src/index.mjs": 'import { Registry } from "./registry.mjs";\nexport const registry = new Registry();\n'
                                 "export function count() { return registry.items.length; }\n",
                "src/types.mjs": 'import { registry } from "./index.mjs";\nexport const FIRST = registry.add("first");\n',
                "src/setup.mjs": 'import { registry } from "./index.mjs";\nexport const READY = registry.add("ready");\n',
                "tests/helper.mjs": 'import { registry } from "../src/index.mjs";\nexport const LATE = registry.add("late");\n',
                "probe.mjs": 'import { registry, count } from "./src/index.mjs";\nimport { FIRST } from "./src/types.mjs";\n'
                             'import { READY } from "./src/setup.mjs";\n'
                             "const thrown = (run) => { try { run(); return null; } catch (error) { return error.message; } };\n"
                             "const seen = { first: FIRST, ready: READY, count: thrown(count), add: thrown(() => registry.add(1)),\n"
                             "               made: thrown(() => new registry.constructor()) };\n"
                             'seen.helper = await import("./tests/helper.mjs").then(() => null, (error) => error.message);\n'
                             "console.log(JSON.stringify(seen));\n"}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        left = []
        (self.root / "src/link.mjs").symlink_to(self.root / "tests/helper.mjs")
        # src/types.mjs is the leaf's and has no function: it is marked as the module beside the leaf is. A
        # file the tree does not hold is passed over, and nothing is written through a link.
        self.assertEqual(es_knockout.knock_out(self.root, ["src/index.mjs", "src/registry.mjs", "src/types.mjs"],
                                               ["src/setup.mjs", "src/absent.mjs", "src/link.mjs"], unreplaced=left), 3)
        self.assertEqual(left, [])
        self.assertNotIn("__nanolize", (self.root / "tests/helper.mjs").read_text())
        run = self.node("probe.mjs")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), {
            "first": 1, "ready": 2,  # what the project's modules ran of the leaf while they were loaded
            "count": "nanolize knockout", "add": "nanolize knockout", "made": "nanolize knockout",  # called afterwards
            "helper": "nanolize knockout"})  # and a file that is no module of the project does not load
        # Where nothing of the leaf can be replaced, no file is changed.
        before = (self.root / "src/setup.mjs").read_text()
        (self.root / "src/data.mjs").write_text("export const DATA = [1];\n")
        self.assertEqual(es_knockout.knock_out(self.root, ["src/data.mjs"], ["src/setup.mjs"]), 0)
        self.assertEqual(((self.root / "src/setup.mjs").read_text(), (self.root / "src/data.mjs").read_text()),
                         (before, "export const DATA = [1];\n"))

    def test_a_module_that_throws_while_it_loads_lets_nothing_through_afterwards(self):
        # A module of the project whose top level throws never comes to its end. What it ran of the leaf before
        # ran as written; afterwards it is on no stack, and the leaf's functions throw as they do after any load.
        for name, text in {
                "src/leaf.mjs": "export function add(a, b) { return a + b; }\n"
                                "export const api = { parse(text) { return Number(text); } };\n"
                                "export class Base { constructor(a) { this.a = a; } }\n"
                                "export class Child extends Base { constructor(a) { super(a); this.b = a; } }\n"
                                "export const FIRST = new Child(add(1, 2));\n",
                "src/config.mjs": 'import { add } from "./leaf.mjs";\nexport const EARLY = add(1, 1);\n'
                                  'throw new Error("no configuration, and " + EARLY);\n',
                "probe.mjs": 'import * as leaf from "./src/leaf.mjs";\n'
                             "const thrown = (run) => { try { run(); return null; } catch (error) { return error.message; } };\n"
                             "const seen = { first: [leaf.FIRST.a, leaf.FIRST.b] };\n"
                             'seen.config = await import("./src/config.mjs").then(() => null, (error) => error.message);\n'
                             "seen.add = thrown(() => leaf.add(1, 2));\n"
                             'seen.member = thrown(() => leaf.api.parse("1"));\n'
                             "seen.child = thrown(() => new leaf.Child(1));\n"
                             "console.log(JSON.stringify(seen));\n"}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        self.assertEqual(es_knockout.knock_out(self.root, ["src/leaf.mjs"], ["src/config.mjs"]), 4)
        run = self.node("probe.mjs")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), {
            "first": [3, 3], "config": "no configuration, and 2",  # what the two modules ran of the leaf while loading
            # and afterwards: a function, a method of an object literal, a constructor behind its super()
            "add": "nanolize knockout", "member": "nanolize knockout", "child": "nanolize knockout"})

    def test_a_file_of_flow_whose_arrow_returns_while_it_loads_loads_as_written(self):
        (self.root / "leaf.js").write_text(EARLY)
        (self.root / "each.js").write_text("const each = {\n  return() {\n    return 2;\n  },\n  delete(key) {\n    return key;\n  },\n};\n"
                                           "const first = each.delete(1);\nfunction leaf() { return first; }\n"
                                           "module.exports = { VALUE: leaf() + each.return(), leaf };\n")
        self.assertEqual(es_knockout.knock_out(self.root, ["leaf.js", "each.js"], []), 2)  # a leaf() each
        for name, value in (("leaf", 1), ("each", 3)):
            run = self.node("-e", "const made = require('./%s.js'); console.log(made.VALUE); made.leaf();" % name)
            self.assertEqual(run.stdout, "%d\n" % value, run.stderr)  # what the module ran of itself ran as written
            self.assertIn("nanolize knockout", run.stderr)  # and once it is loaded its function throws

    def test_an_entry_named_without_its_extension_and_a_module_that_returns_early(self):
        for name, text in {
                "src/leaf.js": "function add(a, b) { return a + b; }\nmodule.exports = { add };\n",
                "src/main.js": 'const { add } = require("./leaf");\nif (add(1, 2) !== 3) { process.exit(1); }\nconsole.log("main ok");\n',
                "src/early.js": 'const { add } = require("./leaf");\nexports.helper = () => add(1, 2);\n'
                                "if (!process.env.FULL) return;\nexports.more = 1;\n",
                "src/main2.js": 'const { helper } = require("./early");\nconsole.log("main2 " + helper());\n',
                "index.js": 'const { add } = require("./src/leaf");\nconsole.log("index " + add(1, 2));\n'}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        self.assertEqual(self.node("src/main").stdout, "main ok\n")
        self.assertEqual(es_knockout.knock_out(self.root, ["src/leaf.js"], ["src/main.js", "src/early.js", "src/main2.js",
                                                                             "index.js"]), 1)
        # The program's own run throws however the program is named: with its extension, without it, by its directory.
        for argv in (["src/main.js"], ["src/main"], ["."], ["index"]):
            run = self.node(*argv)
            self.assertEqual((run.returncode, run.stdout), (1, ""), argv)
            self.assertIn("Error: nanolize knockout", run.stderr)
        # A module that returned early has ended: what it handed out throws like anything called after a load.
        run = self.node("src/main2.js")
        self.assertEqual((run.returncode, run.stdout), (1, ""))
        self.assertIn("Error: nanolize knockout", run.stderr)
        # An ES module, which Node does not name as the program's own: known by the name the program was started with.
        for name, text in {"esm/package.json": '{"type": "module"}\n',
                           "esm/leaf.js": "export function add(a, b) { return a + b; }\n",
                           "esm/index.js": 'import { add } from "./leaf.js";\nconsole.log("esm " + add(1, 2));\n'}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        self.assertEqual(self.node("esm").stdout, "esm 3\n")
        self.assertEqual(es_knockout.knock_out(self.root, ["esm/leaf.js"], ["esm/index.js"]), 1)
        for argv in (["esm/index.js"], ["esm/index"], ["esm"]):
            run = self.node(*argv)
            self.assertEqual((run.returncode, run.stdout), (1, ""), argv)
            self.assertIn("Error: nanolize knockout", run.stderr)
        imported = self.node("--input-type=module", "-e", 'await import("./esm/index.js")')
        self.assertEqual((imported.returncode, imported.stdout), (0, "esm 3\n"))  # imported, it loads as written
        # Started through a link, Node loads the file the link leads to: the entry is that file (where Node
        # can be asked for the file system from a module: 20.16 and later).
        # A CommonJS entry that Node names as the program's own, started by a name that leads to no file (a
        # linked directory, and no extension): that the name cannot be resolved takes nothing back.
        (self.root / "link").symlink_to("src", target_is_directory=True)
        run = self.node("link/main")
        self.assertEqual((run.returncode, run.stdout), (1, ""))
        self.assertIn("Error: nanolize knockout", run.stderr)
        (self.root / "bin").mkdir()
        (self.root / "bin/cli.mjs").symlink_to("../esm/index.js")
        if self.node("-p", "typeof process.getBuiltinModule").stdout.strip() == "function":
            run = self.node("bin/cli.mjs")
            self.assertEqual((run.returncode, run.stdout), (1, ""))
            self.assertIn("Error: nanolize knockout", run.stderr)

    def test_a_loading_module_is_found_on_a_long_stack_and_under_an_encoded_path(self):
        # A module whose file name holds a space (its frames are file URLs, encoded), and one that reaches the
        # leaf while it loads through more frames than a stack trace holds by default (a library's recursion).
        for name, text in {
                "src/leaf.mjs": "export function add(a, b) { return a + b; }\n",
                "src/my mod.mjs": 'import { add } from "./leaf.mjs";\nexport const TABLE = [add(1, 2)];\n',
                "lib/chain.mjs": "export function chain(depth, run) { return depth ? chain(depth - 1, run) : run(1, 2); }\n",
                "src/deep.mjs": 'import { add } from "./leaf.mjs";\nimport { chain } from "../lib/chain.mjs";\n'
                                "export const VALUE = chain(12, add);\n",
                "probe.mjs": 'const { TABLE } = await import("./src/my mod.mjs");\nconst { VALUE } = await import("./src/deep.mjs");\n'
                             'const { add } = await import("./src/leaf.mjs");\nlet thrown = null;\n'
                             "try { add(1, 2); } catch (error) { thrown = error.message; }\n"
                             "console.log(JSON.stringify({ table: TABLE, value: VALUE, thrown }));\n"}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        self.assertEqual(es_knockout.knock_out(self.root, ["src/leaf.mjs"], ["src/my mod.mjs", "src/deep.mjs"]), 1)
        run = self.node("probe.mjs")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), {"table": [3], "value": 3, "thrown": "nanolize knockout"})

    def test_a_commonjs_module_is_knocked_out_the_same_way(self):
        (self.root / "lib.cjs").write_text(
            '"use strict";\nfunction double(value) { return value * 2; }\nconst TABLE = [double(2)];\n'
            "module.exports = { double, TABLE };\n")
        self.assertEqual(es_knockout.rewrite(self.root / "lib.cjs", "lib.cjs"), 1)
        run = self.node("-e", "const lib = require('./lib.cjs'); console.log(JSON.stringify(lib.TABLE)); lib.double(1);")
        self.assertEqual((run.returncode, run.stdout), (1, "[4]\n"))
        self.assertIn("Error: nanolize knockout", run.stderr)

    def test_in_the_programs_entry_the_functions_throw_from_the_start(self):
        # A program's own top level is its run and no import: a file that calls its functions there fails
        # when it is what Node runs, and loads when another module imports it.
        (self.root / "bin").mkdir()
        (self.root / "bin/cli.mjs").write_text("function main() { console.log('ran'); }\nmain();\n")
        self.assertEqual(self.node("bin/cli.mjs").stdout, "ran\n")
        self.assertEqual(es_knockout.rewrite(self.root / "bin/cli.mjs", "bin/cli.mjs"), 1)
        run = self.node("bin/cli.mjs")
        self.assertEqual((run.returncode, run.stdout), (1, ""))
        self.assertIn("Error: nanolize knockout", run.stderr)
        imported = self.node("-e", "import('./bin/cli.mjs')")
        self.assertEqual((imported.returncode, imported.stdout), (0, "ran\n"))


class ReportTests(unittest.TestCase):
    """How a failed run in an export with knocked ES modules is read (leaf_test_validity._outcome)."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def cases(self, body, only=None):
        (self.root / "report.xml").write_text(body, encoding="utf-8")
        found = parse_junit(self.root / "report.xml")
        if only is not None and "case_status" in found:
            found["case_status"] = {case: status for case, status in found["case_status"].items() if case.startswith(only)}
        return found

    def outcome(self, previous, observed, knocked=("src/calc.ts",), argv=None):
        return validity._outcome("regressed", {"status": "failed", "stdout": "", "stderr": "", **observed}, previous,
                                 list(knocked), argv=argv)

    def test_a_case_that_fails_where_the_function_threw_is_a_kill_by_behavior(self):
        previous, observed = self.cases(VITEST, "tests/calc"), self.cases(VITEST_KNOCKED, "tests/calc")
        self.assertEqual(self.outcome(previous, observed), {
            "outcome": "killed", "kill_kind": "behavior",
            "failed_cases": ["tests/calc.test.ts::group > adds", "tests/calc.test.ts::doubles"]})

    def test_a_test_file_that_no_longer_loads_is_an_import_failure(self):
        # vitest reports such a file as one failed case named after the file: the cases of the original are
        # gone, and none of them failed.
        previous, observed = self.cases(VITEST, "tests/setup"), self.cases(VITEST_KNOCKED, "tests/setup")
        self.assertEqual(observed["case_status"], {"tests/setup.test.ts::tests/setup.test.ts": "failed"})
        self.assertEqual(self.outcome(previous, observed), {
            "outcome": "killed", "kill_kind": "import", "failed_cases": ["tests/setup.test.ts::ready"]})
        self.assertEqual(validity.test_problems({"baseline_passed": True, "stability": "stable"},
                                                self.outcome(previous, observed)), ["import_only_knockout_failure"])

    def test_a_report_without_cases_is_said_as_that(self):
        previous = self.cases(VITEST)
        lost = [case for case in previous["case_status"]]
        # The runner wrote a report and reached no test.
        self.assertEqual(self.outcome(previous, self.cases(VITEST_EMPTY)), {
            "outcome": "killed", "kill_kind": "import", "failed_cases": lost, "report": "no_cases"})
        # It wrote none: with the knocked function's error in what it printed the knockout broke what loads
        # the tests, and without it nothing is known.
        thrown = {"stderr": "Error: nanolize knockout\n    at __nanolize_knocked_619e4b1b (file:///x/src/calc.ts:8:359)\n"}
        self.assertEqual(self.outcome(previous, thrown), {"outcome": "killed", "kill_kind": "import", "report": "no_cases"})
        self.assertEqual(self.outcome(previous, {"stderr": "Segmentation fault\n"}),
                         {"outcome": "killed", "kill_kind": "unknown", "report": "no_cases"})

    def test_a_program_without_cases_that_printed_the_error_was_killed_by_behavior(self):
        # A program of the project that Node itself runs, compared by what it prints: its own run called the leaf.
        thrown = {"stderr": "file:///x/src/calc.mjs:9\nError: nanolize knockout\n    at add (file:///x/src/calc.mjs:1:40)\n"}
        program = ["/usr/bin/node", "tests/check.mjs"]
        self.assertEqual(self.outcome({}, thrown, argv=program), {"outcome": "killed", "kill_kind": "behavior"})
        self.assertEqual(self.outcome({}, {"stderr": "exit status 2\n"}, argv=program),
                         {"outcome": "killed", "kill_kind": "unknown"})
        # A test runner, or a launcher's command, whose output is not known here: nothing says that a case ran.
        for argv in (["npm", "test"], ["node", "node_modules/ava/entrypoints/cli.mjs"], ["node", "--test", "tests"], None):
            self.assertEqual(self.outcome({}, thrown, argv=argv), {"outcome": "killed", "kill_kind": "unknown"}, argv)

    def test_a_runner_without_a_report_is_read_by_what_it_prints_of_a_case_and_of_a_file(self):
        # Recorded from vitest 0.34.6 without a reporter: a test file that calls the leaf at its own top level
        # does not load, which is no evidence, and a case that ran and failed is.
        vitest = ["node", "node_modules/vitest/vitest.mjs", "run"]
        not_loaded = (" RUN  v0.34.6 /tree\n\n \u276f tests/eager.test.ts  (0 test)\n\n"
                      "\u23af\u23af\u23af\u23af\u23af\u23af Failed Suites 1 \u23af\u23af\u23af\u23af\u23af\u23af\u23af\n\n"
                      " FAIL  tests/eager.test.ts [ tests/eager.test.ts ]\nError: nanolize knockout\n"
                      " \u276f __nanolize_knocked_649b956b src/leaf.ts:7:500\n \u276f Module.add src/leaf.ts:1:102\n"
                      " \u276f tests/eager.test.ts:3:18\n\n Test Files  1 failed (1)\n      Tests  no tests\n")
        failed = (" RUN  v0.34.6 /tree\n\n \u276f tests/case.test.ts  (1 test | 1 failed) 6ms\n"
                  "   \u276f tests/case.test.ts > adds\n     \u2192 nanolize knockout\n\n"
                  "\u23af\u23af\u23af\u23af\u23af\u23af\u23af Failed Tests 1 \u23af\u23af\u23af\u23af\u23af\u23af\u23af\n\n"
                  " FAIL  tests/case.test.ts > adds\nError: nanolize knockout\n"
                  " \u276f __nanolize_knocked_649b956b src/leaf.ts:7:500\n \u276f Module.add src/leaf.ts:1:102\n"
                  " \u276f tests/case.test.ts:3:29\n\n Test Files  1 failed (1)\n      Tests  1 failed (1)\n")
        self.assertEqual(self.outcome({}, {"stdout": not_loaded}, argv=vitest), {"outcome": "killed", "kill_kind": "import"})
        self.assertEqual(self.outcome({}, {"stdout": failed}, argv=vitest), {"outcome": "killed", "kill_kind": "behavior"})
        self.assertEqual(self.outcome({}, {"stdout": failed.replace(" FAIL ", "\x1b[41m FAIL \x1b[49m")}, argv=vitest),
                         {"outcome": "killed", "kill_kind": "behavior"})
        # A case of a file that did not load is none, and one of a file that loaded beside it is.
        both = not_loaded + failed.replace("tests/case.test.ts", "tests/eager.test.ts")
        self.assertEqual(es_knockout.kill_kind(both, reported=False), "import")
        self.assertEqual(es_knockout.kill_kind(not_loaded + failed, reported=False), "behavior")
        # The same of the other runners' own lines.
        error = "Error: nanolize knockout\n"
        for printed, kind in (
                ("FAIL src/x.test.js\n  \u25cf group \u203a adds\n\n    nanolize knockout\n", "behavior"),
                ("FAIL src/x.test.js\n  \u25cf Test suite failed to run\n\n    nanolize knockout\n", "import"),
                ("FAIL src/x.test.js\n  \u25cf Test suite failed to run\n\n    nanolize knockout\n"
                 "FAIL src/y.test.js\n  \u25cf group \u203a adds\n", "behavior"),
                ("not ok 1 - doubles\n  ---\n  error: 'nanolize knockout'\n", "behavior"),
                ("not ok 1 - /tree/tests/eager.test.mjs\n  ---\n  exitCode: 1\n  error: 'test failed'\n" + error, "import"),
                ("\u2716 doubles (0.5ms)\n  " + error, "behavior"),
                ("\u2716 /tree/tests/eager.test.mjs (60ms)\n  'test failed'\n" + error, "import"),
                # A summary and a runner whose lines are not known here say nothing of a case.
                ("  1 passing\n  2 failing\n\n  1) group\n       adds:\n     " + error, "unknown"),
                ("\u2716 failing tests:\n\n" + error, "unknown"), ("\u25cf Validation Warning:\n\n" + error, "unknown")):
            self.assertEqual(es_knockout.kill_kind(printed, reported=False), kind, printed)

    def test_a_case_and_a_file_are_told_by_the_runners_own_marks(self):
        read = lambda printed: es_knockout.kill_kind(printed, reported=False)  # noqa: E731
        # The Node test runner: a case is one whatever its name looks like; a describe whose body failed ran
        # no case, and a file that did not load is told by the exit status of its process.
        self.assertEqual([read(NODE_NAMES_TAP), read(NODE_NAMES_SPEC)], ["behavior", "behavior"])
        self.assertEqual([read(NODE_SUITE_TAP), read(NODE_SUITE_SPEC), read(NODE_FILE_TAP)], ["import"] * 3)
        self.assertIn("not ok 1 - joins a/b paths", NODE_NAMES_TAP)
        self.assertIn("\u2716 reads config.js (", NODE_NAMES_SPEC)
        parent = "not ok 1 - group\n  ---\n  type: 'suite'\n  failureType: 'subtestsFailed'\n  error: '1 subtest failed'\n"
        self.assertEqual(read(parent + "Error: nanolize knockout\n"), "unknown")  # its cases are entries of their own
        # jest: a test outside any describe has no separator; jest's own headings and a line without a file are none.
        knocked = "\n    nanolize knockout\n"
        self.assertEqual(read("FAIL src/a.test.js\n  \u25cf adds\n" + knocked), "behavior")
        for heading in es_knockout.JEST_HEADINGS[1:]:
            self.assertEqual(read("FAIL src/a.test.js\n  \u25cf " + heading + ":\n" + knocked), "unknown", heading)
        self.assertEqual(read("\u25cf adds\n" + knocked), "unknown")
        self.assertEqual(read("FAIL src/a.test.js\n  \u25cf Test suite failed to run\n" + knocked
                              + "  \u25cf  TCPSERVERWRAP\n"), "import")
        # vitest with named projects.
        error = "Error: nanolize knockout\n"
        self.assertEqual(read(" FAIL  |unit| src/a.test.ts > math > adds\n" + error), "behavior")
        self.assertEqual(read(" FAIL  |unit| src/a.test.ts [ src/a.test.ts ]\n" + error), "import")
        self.assertEqual(read(" FAIL  |unit| src/a.test.ts [ src/a.test.ts ]\n FAIL  |unit| src/a.test.ts > adds\n" + error),
                         "import")

    def test_a_warning_and_a_summary_are_no_case(self):
        # Recorded from jest 25.5.4 (a configuration key it does not know) and from the Node test runner's spec
        # reporter (Node 20.18.1), each for a test file that calls the leaf at its own top level: the file did
        # not load, and the only lines that look like a failed case are the runner's warning and its summary.
        jest = ('\u25cf Validation Warning:\n\n  Unknown option "unknownOption" with value 1 was found.\n'
                "  This is probably a typing mistake. Fixing it will remove this message.\n\n"
                "  Configuration Documentation:\n  https://jestjs.io/docs/configuration.html\n\n"
                "FAIL test/a.test.js\n  \u25cf Test suite failed to run\n\n    nanolize knockout\n\n"
                "      at __nanolize_knocked_0cbf5e88 (src/leaf.js:6:568)\n      at add (src/leaf.js:1:71)\n"
                "      at Object.<anonymous> (test/a.test.js:2:18)\n\n"
                "Test Suites: 1 failed, 1 total\nTests:       0 total\nSnapshots:   0 total\nTime:        8.028s\n"
                "Ran all test suites matching /test\\/a.test.js/i.\n")
        spec = ("Error: nanolize knockout\n    at __nanolize_knocked_6be9ad0d (file:///tree/src/leaf.mjs:5:568)\n"
                "    at add (file:///tree/src/leaf.mjs:1:78)\n    at file:///tree/test/a.test.mjs:4:18\n"
                "    at ModuleJob.run (node:internal/modules/esm/module_job:234:25)\n\nNode.js v20.18.1\n"
                "\u2716 /tree/test/a.test.mjs (31.051161ms)\n  'test failed'\n\n\u2139 tests 1\n\u2139 suites 0\n\u2139 pass 0\n"
                "\u2139 fail 1\n\u2139 cancelled 0\n\u2139 skipped 0\n\u2139 todo 0\n\u2139 duration_ms 34.551148\n\n"
                "\u2716 failing tests:\n\ntest at test/a.test.mjs:1:1\n\u2716 /tree/test/a.test.mjs (31.051161ms)\n  'test failed'\n")
        self.assertEqual(self.outcome({}, {"stdout": jest}, argv=["node", "node_modules/jest/bin/jest.js"]),
                         {"outcome": "killed", "kill_kind": "import"})
        self.assertEqual(self.outcome({}, {"stdout": spec}, argv=["node", "--test", "--test-reporter=spec", "test"]),
                         {"outcome": "killed", "kill_kind": "import"})
        self.assertFalse(es_knockout.plain_program(["node", "--test=only", "test"]))
        self.assertTrue(es_knockout.plain_program(["node", "bin/cli.js", "--tests"]))

    def test_a_knockout_of_python_files_alone_is_read_as_it_was(self):
        previous = self.cases(VITEST)
        thrown = {"stderr": "Error: nanolize knockout\n    at add (file:///x/src/calc.mjs:1:40)\n"}
        self.assertEqual(self.outcome({}, thrown, ["core.py"]), {"outcome": "killed", "kill_kind": "unknown"})
        self.assertEqual(self.outcome(previous, thrown, ["core.py"]), {"outcome": "killed", "kill_kind": "unknown"})
        # A leaf of both: a Python traceback is read as before, and what is not one as an ES module's.
        python = {"stderr": 'Traceback (most recent call last):\n  File "check.py", line 3, in main\n'
                            "NotImplementedError: nanolize knockout\n"}
        self.assertEqual(self.outcome({}, python, ["core.py", "web/app.ts"]), {"outcome": "killed", "kill_kind": "behavior"})
        self.assertEqual(self.outcome({}, thrown, ["core.py"], argv=["node", "tests/check.mjs"]),
                         {"outcome": "killed", "kill_kind": "unknown"})
        self.assertEqual(self.outcome({}, python, ["core.py"]), {"outcome": "killed", "kill_kind": "behavior"})


class SourceTests(unittest.TestCase):
    """Which files of a leaf a knockout rewrites."""

    # A project without Python source, and the same with a Python file in one leaf.
    ES = {"selection": {"kept": ["app", "web", "both", "tool", "types"]},
          "manifest": {"carry": ["web/vendor.js"]},
          "capabilities": [
              {"id": "app", "parent": None, "files": []},
              {"id": "web", "parent": "app", "files": ["web/app.ts", "web/view.tsx", "web/types.d.ts", "web/vendor.js",
                                                       "shared/util.ts"]},
              {"id": "both", "parent": "app", "files": ["tools/gen.mjs", "shared/util.ts"]},
              {"id": "tool", "parent": "app", "files": ["tool/main.go"]},
              {"id": "types", "parent": "app", "files": ["types/index.d.ts"]}]}
    PYTHON = {**ES, "capabilities": [{**node, "files": [*node["files"], *(["tools/gen.py"] if node["id"] == "both" else [])]}
                                     for node in ES["capabilities"]]}

    def files(self, plan, **options):
        return {leaf: list(files) for leaf, files in validity.knockout_sources(plan, ".", **options).items()}

    def test_a_leaf_is_knocked_out_in_its_own_es_modules_in_a_project_without_python(self):
        # Its own files, by ecosystem: no declaration file, no file a job keeps as the original's (a carried
        # one, in a leaf an author writes other files of), no file it shares, nothing of another language.
        own = {"web": ["web/app.ts", "web/view.tsx"], "both": ["tools/gen.mjs"], "tool": [], "types": []}
        self.assertEqual(validity.exclusive_sources(self.ES, "node"), own)
        self.assertEqual(validity.exclusive_sources(self.ES), dict.fromkeys(own, []))
        self.assertEqual(self.files(self.ES, node=True), own)
        sources = validity.knockout_sources(self.ES, ".", node=True)
        self.assertEqual({(files.only, files.placed) for files in sources.values()}, {(None, None)})
        # The project's other ES modules are marked beside a leaf that has any: its source, no test, no declaration.
        inventory = dict.fromkeys(["web/app.ts", "web/view.tsx", "web/types.d.ts", "web/vendor.js", "shared/util.ts",
                                   "tools/gen.mjs", "tool/main.go"], {})
        beside = {leaf: files.beside for leaf, files in validity.knockout_sources({**self.ES, "inventory": inventory}, ".",
                                                                                  node=True).items()}
        self.assertEqual(beside, {"web": ["shared/util.ts", "tools/gen.mjs", "web/vendor.js"],
                                  "both": ["shared/util.ts", "web/app.ts", "web/vendor.js", "web/view.tsx"],
                                  "tool": None, "types": None})
        # What slows a leaf and what designs its tests ask as before, and get the Python files alone.
        self.assertEqual(self.files(self.ES), dict.fromkeys(own, []))
        # Of the leaves without a file to knock out, the one of another language has nothing to knock out; a
        # leaf of ES modules is judged by knockouts, also where it shares every file (the reason names no language).
        self.assertTrue(validity.es_knocked(self.ES))
        self.assertEqual(validity.nothing_to_knock_out(self.ES, {leaf: [] for leaf in own}), {"tool"})
        self.assertEqual([validity._no_source(self.ES, leaf) for leaf in ("web", "tool")],
                         ["no_exclusive_source", "no_exclusive_python_source"])
        self.assertTrue(validity.discriminates({"outcome": "not_assessable", "reason": "no_exclusive_source"}))

    def test_the_test_files_the_retained_checks_name_are_marked_beside_a_leaf(self):
        # The test file a check names by a word of its command, the one it names as an input, the files of a
        # directory it names; not a test file that no retained check names, and no file that is no ES module.
        tests = {name: {"category": "test"} for name in ("web/app.test.ts", "tests/fixtures/sample.ts", "tests/unit/a.test.mjs",
                                                          "tests/unit/b.test.mjs", "tests/other.test.ts", "tests/data.json")}
        inventory = dict.fromkeys(["web/app.ts", "web/view.tsx", "shared/util.ts", "tools/gen.mjs"], {})
        plan = {**self.ES, "inventory": inventory, "size_measurement": {"excluded_files": {**tests, "README.md": {"category": "documentation"}}},
                "checks": {"retained": [
                    {"name": "app", "argv": ["node", "node_modules/vitest/vitest.mjs", "run", "web/app.test.ts"],
                     "inputs": ["tests/fixtures/sample.ts", "tests/data.json"]},
                    {"name": "unit", "argv": ["npx", "vitest", "run", "tests/unit"]}]}}
        named = ["tests/fixtures/sample.ts", "tests/unit/a.test.mjs", "tests/unit/b.test.mjs", "web/app.test.ts"]
        self.assertEqual(validity.named_tests(plan), named)
        sources = validity.knockout_sources(plan, ".", node=True)
        self.assertEqual(sources["web"].beside, ["shared/util.ts", "tools/gen.mjs", *named])
        self.assertEqual(sources["both"].beside, ["shared/util.ts", "web/app.ts", "web/view.tsx", *named])
        self.assertEqual((sources["tool"].beside, list(sources["web"])), (None, ["web/app.ts", "web/view.tsx"]))

    def test_in_a_plan_with_python_source_the_es_modules_of_a_leaf_that_is_node_s_are_knocked_out_and_no_other_s(self):
        # One Python file in a capability the selection keeps. The line is drawn leaf by leaf, by each leaf's own
        # source: the leaf of TypeScript is knocked out in its modules, as in a project without Python; the leaf
        # that owns the Python file beside a module is a Python leaf, knocked out in Python alone as it always
        # was; the Go leaf has nothing to knock out. (Before, the one Python file decided for the selection: no
        # ES module was touched and no leaf had nothing to knock out.)
        for plan in (self.PYTHON,):
            self.assertTrue(validity.python_plan(plan))
            self.assertTrue(validity.es_knocked(plan))
            self.assertEqual(validity.es_leaves(plan), {"web", "types"})
            self.assertEqual([validity.es_knocked(plan, leaf) for leaf in ("web", "both", "tool")], [True, False, False])
            self.assertEqual(validity.nothing_to_knock_out(plan, {}), {"tool"})
            self.assertEqual({leaf: (files.beside, files.placed, files.exports)
                              for leaf, files in validity.knockout_sources(plan, ".", node=True).items()},
                             {"web": ([], None, None), "both": (None, None, None), "tool": (None, None, None),
                              "types": (None, None, None)})
        self.assertEqual(self.files(self.PYTHON, node=True), {"web": ["web/app.ts", "web/view.tsx"], "both": ["tools/gen.py"],
                                                              "tool": [], "types": []})
        self.assertEqual(self.files(self.PYTHON), {"web": [], "both": ["tools/gen.py"], "tool": [], "types": []})
        self.assertEqual([validity._no_source(self.PYTHON, leaf) for leaf in ("web", "both", "tool")],
                         ["no_exclusive_source", "no_exclusive_python_source", "no_exclusive_python_source"])
        self.assertFalse(validity.python_plan(self.ES))
        # The selection decides, not the inventory: a Python file that no selected capability owns (a helper script
        # of a project of another language) makes no Python selection, and a capability that owns one makes it
        # only while it is selected.
        self.assertFalse(validity.python_plan({**self.ES, "inventory": {"web/app.ts": {}, "setup.py": {}}}))
        self.assertTrue(validity.python_plan({**self.PYTHON, "inventory": {"web/app.ts": {}, "tool/main.go": {}}}))
        self.assertFalse(validity.python_plan({**self.PYTHON, "selection": {"kept": ["app", "web", "tool", "types"]}}))
        self.assertTrue(validity.es_knocked({**self.PYTHON, "selection": {"kept": ["app", "web", "tool", "types"]}}))
        self.assertEqual(validity.structure_places({**self.PYTHON, "understanding": {}}, ["/nowhere"]), {})
        manifest = {"capabilities": [{"id": "web", "surface": "external", "interface": [
            graph_contract.es_entry("shared/util.ts", "format", "function")]}]}
        # The exports a contract assigns in a shared file: those of the leaf that is Node's, none of the Python leaf's.
        self.assertEqual(validity.contract_exports({**self.PYTHON, "manifest": manifest}), {"web": {"shared/util.ts": ["format"]}})
        both = {"capabilities": [{"id": "both", "surface": "external", "interface": [
            graph_contract.es_entry("shared/util.ts", "parse", "function")]}]}
        self.assertEqual(validity.contract_exports({**self.PYTHON, "manifest": both}), {})
        self.assertEqual(validity.contract_exports({**self.ES, "manifest": both}), {"both": {"shared/util.ts": ["parse"]}})
        self.assertEqual(validity.contract_exports({**self.ES, "manifest": manifest}), {"web": {"shared/util.ts": ["format"]}})

    def test_a_contract_assigns_a_leaf_exports_of_a_file_it_shares(self):
        # A converted manifest fixes the exports of ES modules ("Export name of path"). In a file two selected
        # capabilities share, the exports a leaf's interface names are the leaf's.
        entry = graph_contract.es_entry
        manifest = {"carry": ["web/vendor.js"], "capabilities": [
            {"id": "app"},
            {"id": "web", "surface": "external", "interface": [
                entry("shared/util.ts", "format", "function"), entry("shared/util.ts", "Table", "class"),
                entry("web/app.ts", "run", "function"), "Public callable pkg.run()"]},
            {"id": "both", "surface": "external", "interface": [entry("shared/util.ts", "parse", "function"),
                                                               entry("elsewhere/x.ts", "x")]},
            {"id": "tool", "surface": "internal"}, {"id": "types", "surface": "internal"}]}
        plan = {**self.ES, "manifest": manifest}
        self.assertEqual(validity.shared_sources(plan, "node"),
                         {"web": ["shared/util.ts"], "both": ["shared/util.ts"], "tool": [], "types": []})
        self.assertEqual(validity.contract_exports(plan), {"web": {"shared/util.ts": ["Table", "format"]},
                                                           "both": {"shared/util.ts": ["parse"]}})
        sources = validity.knockout_sources(plan, ".", node=True)
        self.assertEqual({leaf: (list(files), files.exports) for leaf, files in sources.items() if files}, {
            "web": (["shared/util.ts", "web/app.ts", "web/view.tsx"], {"shared/util.ts": ["Table", "format"]}),
            "both": (["shared/util.ts", "tools/gen.mjs"], {"shared/util.ts": ["parse"]})})
        inventory = dict.fromkeys(["web/app.ts", "web/view.tsx", "shared/util.ts", "tools/gen.mjs"], {})
        beside = validity.knockout_sources({**plan, "inventory": inventory}, ".", node=True)["web"].beside
        self.assertEqual(beside, ["tools/gen.mjs"])  # the shared file is knocked out, in part, and not only marked
        # Without a graph contract, and for what slows a leaf and designs its tests, as before.
        self.assertEqual(validity.contract_exports(self.ES), {})
        self.assertEqual(validity.contract_exports({**self.ES, "manifest": {"capabilities": [{"id": "web", "interface": [
            entry("shared/util.ts", "format")]}]}}), {})
        self.assertEqual(self.files(plan), dict.fromkeys(("web", "both", "tool", "types"), []))

    def test_pythons_own_files_are_asked_as_they_were(self):
        # Python's files are the ones whose names end in ``.py``, as on main: ``X.PY`` is none, and a file named
        # ``.py`` is one (the table of ecosystems, which the other ecosystems are asked through, says no of it).
        plan = {"selection": {"kept": ["app", "upper", "other"]}, "capabilities": [
            {"id": "app", "parent": None, "files": []},
            {"id": "upper", "parent": "app", "files": ["pkg/X.PY", "pkg/y.py", "pkg/.py", "both/.py"]},
            {"id": "other", "parent": "app", "files": ["both/.py"]}]}
        self.assertEqual(validity.exclusive_sources(plan), {"upper": ["pkg/.py", "pkg/y.py"], "other": []})
        self.assertEqual(validity.shared_sources(plan), {"upper": ["both/.py"], "other": ["both/.py"]})

    def test_the_table_of_ecosystems_says_whether_es_modules_are_knocked_out(self):
        from nanolize import ecosystems
        without = {**ecosystems.ECOSYSTEMS, "node": dataclasses.replace(ecosystems.get("node"), knockouts=False)}
        with patch.object(ecosystems, "ECOSYSTEMS", without):
            self.assertEqual(self.files(self.ES, node=True), dict.fromkeys(("web", "both", "tool", "types"), []))

    def test_the_places_of_a_structure_index_go_with_the_plan(self):
        # As a matrix's plan carries them, to a compute node too (lists, as JSON has them).
        places = {"web/app.ts": [[3, 0, "run"]], "tools/gen.py": [[1, 0, "gen"]], "elsewhere.ts": [[1, 0, "x"]]}
        sources = validity.knockout_sources({**self.ES, validity.PLACES: places}, ".", node=True)
        self.assertEqual(sources["web"].placed, {"web/app.ts": [[3, 0, "run"]]})
        self.assertIsNone(sources["both"].placed)
        text = "export function run() { return 1; }\nexport function rest() { return 2; }\n"
        found = es_knockout.knock(text, "web/app.ts", places=[[1, 7, "run"], [1, 7, "run"]])
        self.assertEqual((found["bodies"], found["reader"]), (2, 1))  # the index's function, and the one the reader adds

    def test_the_records_sentence_says_what_the_knockout_does(self):
        said = validity.ES_MODULES
        for words in ("In a selection without Python source", "against every check", "is on the call's stack",
                      "the members of object literals", "that a call keeps", "is named in a pair's unreplaced",
                      "a failed case of a test file that loaded", "a plain program with Node",
                      "only expects some error passes", "compiled output", "share are not assessed",
                      "mocha's output is not read", "a launcher that imports it"):
            self.assertIn(words, said)
        self.assertNotIn("is not replaced. A check", said)
        self.assertTrue(validity.ES_BY_CONTRACT.startswith(said.rsplit(" Such files", 1)[0]))


CALC = '''export function add(a, b) { return a + b; }
export const twice = (value) => value * 2;
export const TABLE = [twice(1), twice(2)];
export const hooks = [];
''' + 'hooks.push(() => "a callback the module registers while it loads");\n' * 14
CALC_TEST = '''import test from "node:test";
import assert from "node:assert/strict";
import { add, twice } from "../src/calc.mjs";
test("adds", () => { assert.equal(add(1, 2), 3); });
test("doubles", () => { assert.equal(twice(2), 4); });
'''
TABLE_TEST = '''import test from "node:test";
import assert from "node:assert/strict";
import { TABLE } from "../src/calc.mjs";
test("table", () => { assert.deepEqual(TABLE, [2, 4]); });
'''
SETUP_TEST = '''import test from "node:test";
import assert from "node:assert/strict";
import { READY } from "../src/setup.mjs";
test("ready", () => { assert.equal(READY, 42); });
'''
EAGER_TEST = '''import test from "node:test";
import assert from "node:assert/strict";
import { twice } from "../src/calc.mjs";
const READY = twice(21);
test("eager", () => { assert.equal(READY, 42); });
'''


@unittest.skipUnless(NODE and shutil.which("git"), "node and git are not on PATH")
class LeafOfEsModulesTests(unittest.TestCase):
    """A plain JavaScript project tested with Node's own runner, in the validity step of a baseline."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        for name, text in {
                "package.json": '{"name": "fixture", "type": "module", "private": true}\n',
                "src/calc.mjs": CALC,
                # Another capability's: its top level calls the leaf after the leaf's module was loaded.
                "src/setup.mjs": 'import { twice } from "./calc.mjs";\nexport const READY = twice(21);\n',
                "src/text.mjs": "export function shout(text) { return text.toUpperCase(); }\n",
                "tool/run.rb": "def run(value) = value\n",
                "tests/calc.test.mjs": CALC_TEST, "tests/table.test.mjs": TABLE_TEST, "tests/setup.test.mjs": SETUP_TEST,
                "tests/eager.test.mjs": EAGER_TEST,
                "tests/text.check.mjs": 'import { shout } from "../src/text.mjs";\nconsole.log(shout("a"));\n'}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        cases = [NODE, "--test", "--test-reporter=junit", "--test-reporter-destination={junit_path}"]
        python = [sys.executable, "-B", "-c"]
        self.manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Validate the tests of a leaf of ES modules",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "calc", "label": "Calc", "parent": "app", "required": True, "paths": ["src/calc.mjs"]},
                {"id": "setup", "label": "Setup", "parent": "app", "paths": ["src/setup.mjs"], "depends_on": ["calc"]},
                {"id": "text", "label": "Text", "parent": "app", "paths": ["src/text.mjs"]},
                {"id": "ruby", "label": "Ruby", "parent": "app", "paths": ["tool/run.rb"]},
            ],
            "checks": [
                {"name": "calc-cases", "capabilities": ["calc"], "argv": [*cases, "tests/calc.test.mjs"]},
                {"name": "calc-table", "capabilities": ["calc"], "argv": [*cases, "tests/table.test.mjs"]},
                {"name": "calc-setup", "capabilities": ["calc"], "argv": [*cases, "tests/setup.test.mjs"]},
                {"name": "calc-eager", "capabilities": ["calc"], "argv": [*cases, "tests/eager.test.mjs"]},
                # A check that no program of Node's starts and that never loads the leaf's module: judged like any other.
                {"name": "calc-reads", "capabilities": ["calc"], "argv": [
                    *python, "import pathlib; assert 'twice' in pathlib.Path('src/calc.mjs').read_text()"]},
                {"name": "text-program", "capabilities": ["text"], "compare": "output",
                 "argv": [NODE, "tests/text.check.mjs"]},
                {"name": "ruby-reads", "capabilities": ["ruby"], "argv": [
                    *python, "import pathlib; assert 'run' in pathlib.Path('tool/run.rb').read_text()"]},
            ],
        }
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def baseline(self, plan):
        # The validity step alone: whether a job could start from this manifest is not what is asked here.
        return scoped.capture_capability_baseline(self.root, plan, allow_execution=True, check_validation=POLICY,
                                                  _require_readiness=False)

    def test_the_checks_of_a_leaf_of_es_modules_are_judged_by_its_knockout(self):
        exports, tree_runs = [], validity._tree_runs

        def recording(root, commit, snapshot, tree, knocked, names, *rest, **options):
            exports.append((tree.name, list(knocked), sorted(names)))
            return tree_runs(root, commit, snapshot, tree, knocked, names, *rest, **options)
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        with patch.object(validity, "_tree_runs", recording):
            baseline = self.baseline(plan)
        record = baseline["validity"]
        matrix = named(record["matrix"])
        # A case that passed and fails where a function of the leaf threw: a valid test of the leaf.
        self.assertEqual(matrix["calc-cases"], {"calc": {"outcome": "killed", "kill_kind": "behavior",
                                                         "failed_cases": ["adds", "doubles"],
                                                         "functions_from": "reader"}})
        # A test of what the module made while it was loaded passes: no valid test. The pair says that the leaf
        # was knocked out in part and names what was not replaced: the callbacks its file registers, twelve of
        # the fourteen and how many more.
        table = matrix["calc-table"]["calc"]
        self.assertEqual({key: value for key, value in table.items() if key != "unreplaced"}, {
            "outcome": "survived", "functions_from": "reader", "partly_knocked_out": True, "unreplaced_more": 2})
        self.assertEqual((len(table["unreplaced"]), table["unreplaced"][0]), (12, "src/calc.mjs:line 10 (arrow)"))
        # So does a test of what another module of the project made of the leaf while that module was loaded.
        self.assertEqual(matrix["calc-setup"], matrix["calc-table"])
        # A test file that calls the leaf at its own top level no longer loads and lost its case: an
        # import failure, which is no evidence.
        self.assertEqual((matrix["calc-eager"]["calc"]["outcome"], matrix["calc-eager"]["calc"]["kill_kind"]),
                         ("killed", "import"))
        problems = validity.leaf_tests(plan, record)
        # A check that only reads the file is judged like every check of the project, whatever program starts
        # it: it passes with the leaf knocked out, and is no valid test.
        self.assertEqual(matrix["calc-reads"]["calc"]["outcome"], "survived")
        self.assertEqual(problems["calc"], {"calc-cases": [], "calc-table": ["no_behavioral_knockout_failure"],
                                            "calc-setup": ["no_behavioral_knockout_failure"],
                                            "calc-eager": ["import_only_knockout_failure"],
                                            "calc-reads": ["no_behavioral_knockout_failure"]})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["calc"], ["calc-cases"])
        said = [issue["detail"] for issue in record["issues"] if issue["code"] == "leaf_knockout_not_assessable"]
        self.assertEqual(len(said), 1)  # the Ruby leaf's alone: of no leaf of ES modules is it said that no knockout is possible
        # A program that is run and compared, without cases: it printed the knocked function's error.
        self.assertEqual(matrix["text-program"], {"text": {"outcome": "killed", "kill_kind": "behavior",
                                                           "functions_from": "reader"}})
        # A leaf of another language has nothing to knock out: its check counts as it passed and is in no export.
        self.assertEqual(matrix["ruby-reads"], {"ruby": {"outcome": "not_assessable", "reason": "no_exclusive_python_source",
                                                         "nothing_to_knock_out": True}})
        self.assertFalse([names for _, _, names in exports if "ruby-reads" in names])
        # The checks of the ES modules went through the control export and the knockouts.
        control = next(names for name, knocked, names in exports if name == "control")
        self.assertEqual(control, ["calc-cases", "calc-eager", "calc-reads", "calc-setup", "calc-table", "text-program"])
        knocked = {tuple(files) for name, files, names in exports if name != "control" and names and files}
        self.assertEqual(knocked, {("src/calc.mjs",), ("src/text.mjs",)})
        # The record's first sentence says what was knocked out in this plan, in the place of Python's.
        self.assertEqual(record["limitations"], [validity.ES_MODULES,
                                                 "Valid checks are bounded evidence, never proof of semantic equivalence."])
        self.assertEqual(baseline["verification_status"], "ready")

    def test_in_a_project_with_python_source_the_leaf_of_es_modules_is_knocked_out_in_its_modules_all_the_same(self):
        # The same project with one Python file in a selected capability of its own. Each leaf is judged by its own
        # language: the leaf of ES modules is knocked out in its module and its check of cases is killed by
        # behavior, as in the project without the Python file; the Ruby leaf, of a language no table has, is what
        # it always was beside Python; and the record says what it said of the Python files and, beside it, what
        # was done to the modules. (Before, the one Python file decided for the selection: no ES module was
        # rewritten or marked, and the pair of calc-cases was not_assessable / no_exclusive_python_source.)
        (self.root / "tools").mkdir()
        (self.root / "tools/gen.py").write_text("def gen(value):\n    return value + 1\n")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "a Python file"],
                       cwd=self.root, check=True, capture_output=True)
        self.manifest["capabilities"] = [item for item in self.manifest["capabilities"] if item["id"] in ("app", "calc", "ruby")]
        self.manifest["capabilities"].append({"id": "gen", "label": "Gen", "parent": "app", "paths": ["tools/gen.py"]})
        self.manifest["checks"] = [item for item in self.manifest["checks"] if item["name"] in ("calc-cases", "ruby-reads")]
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        record = self.baseline(plan)["validity"]
        # (Each failed case under its own name: the class Node's reporter gives it differs with Node's version.)
        self.assertEqual(named(record["matrix"]), {
            "calc-cases": {"calc": {"outcome": "killed", "kill_kind": "behavior", "failed_cases": ["adds", "doubles"],
                                    "functions_from": "reader"}},
            "ruby-reads": {"ruby": {"outcome": "not_assessable", "reason": "no_exclusive_python_source"}}})
        self.assertEqual(record["limitations"], [
            "Knockouts replace function bodies of Python files owned by one selected leaf; "
            "shared files and other languages are not assessed.",
            "Valid checks are bounded evidence, never proof of semantic equivalence.",
            validity.ES_BY_LEAF])

    def test_what_was_not_replaced_is_said_for_the_leaves_a_check_is_a_test_of(self):
        # With every pair in scope a check is also run against the leaves it does not declare. The record
        # stays small: what a knockout left of a leaf is named on the pairs of that leaf's own checks.
        self.manifest["capabilities"] = [item for item in self.manifest["capabilities"] if item["id"] in ("app", "calc", "text")]
        self.manifest["checks"] = [item for item in self.manifest["checks"] if item["name"] in ("calc-table", "text-program")]
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        with patch.dict(POLICY, {"knockout_scope": "all"}):
            matrix = self.baseline(plan)["validity"]["matrix"]
        read = {"functions_from": "reader"}
        self.assertEqual(sorted(matrix["calc-table"]["calc"]), ["functions_from", "outcome", "partly_knocked_out",
                                                               "unreplaced", "unreplaced_more"])
        self.assertEqual(matrix["calc-table"]["text"], {"outcome": "survived", **read})
        self.assertEqual(matrix["text-program"], {"calc": {"outcome": "survived", **read},
                                                  "text": {"outcome": "killed", "kill_kind": "behavior", **read}})

    def test_a_leaf_is_knocked_out_in_the_exports_a_contract_assigns_it_in_a_shared_file(self):
        # Two capabilities of one file. The contract says which export is whose; a knockout of one replaces
        # its export's function and leaves the other's, and a check that passes then is told what was replaced.
        (self.root / "src/pair.mjs").write_text("export function left(value) { return value + 1; }\n"
                                                "export function right(value) { return value - 1; }\n")
        for name in ("left", "right"):
            (self.root / ("tests/%s.test.mjs" % name)).write_text(
                'import test from "node:test";\nimport assert from "node:assert/strict";\n'
                'import { %s } from "../src/pair.mjs";\ntest("%s", () => { assert.equal(typeof %s(1), "number"); });\n'
                % (name, name, name))
        subprocess.run(["git", "add", "."], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "a shared file"],
                       cwd=self.root, check=True, capture_output=True)
        cases = [NODE, "--test", "--test-reporter=junit", "--test-reporter-destination={junit_path}"]
        self.manifest["capabilities"] = [
            {"id": "app", "label": "App", "parent": None, "required": True},
            *({"id": name, "label": name, "parent": "app", "paths": ["src/pair.mjs"], "surface": "external",
               "interface": [graph_contract.es_entry("src/pair.mjs", name, "function")]} for name in ("left", "right"))]
        self.manifest["checks"] = [
            {"name": "left-own", "capabilities": ["left"], "argv": [*cases, "tests/left.test.mjs"]},
            {"name": "left-other", "capabilities": ["left"], "argv": [*cases, "tests/right.test.mjs"]},
            {"name": "right-own", "capabilities": ["right"], "argv": [*cases, "tests/right.test.mjs"]}]
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        record = self.baseline(plan)["validity"]
        killed = {"outcome": "killed", "kill_kind": "behavior", "functions_from": "reader"}
        self.assertEqual(named(record["matrix"]), {
            "left-own": {"left": {**killed, "failed_cases": ["left"]}},
            "left-other": {"left": {"outcome": "survived", "functions_from": "reader", "replaced": ["src/pair.mjs:left"]}},
            "right-own": {"right": {**killed, "failed_cases": ["right"]}}})
        self.assertIn(validity.ES_BY_CONTRACT, record["limitations"])
        self.assertNotIn(validity.ES_MODULES, record["limitations"])
        said = next(issue["detail"] for issue in record["issues"] if issue["code"] == "check_not_discriminative")
        self.assertTrue(said.endswith(validity.SHARED_SURVIVAL))

    def test_a_record_of_python_leaves_alone_says_what_it_said(self):
        (self.root / "tools").mkdir()
        (self.root / "tools/gen.py").write_text("def gen(value):\n    return value + 1\n")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "a Python file"],
                       cwd=self.root, check=True, capture_output=True)
        self.manifest["capabilities"] = [self.manifest["capabilities"][0],
                                         {"id": "gen", "label": "Gen", "parent": "app", "paths": ["tools/gen.py"]}]
        self.manifest["checks"] = [{"name": "both-python", "capabilities": ["gen"], "compare": "output",
                                    "env": {"PYTHONPATH": "tools"}, "argv": [sys.executable, "-B", "-c",
                                                                             "import gen; assert gen.gen(1) == 2"]}]
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        record = self.baseline(plan)["validity"]
        self.assertEqual(record["matrix"], {"both-python": {"gen": {"outcome": "killed", "kill_kind": "behavior"}}})
        self.assertEqual(record["limitations"], [
            "Knockouts replace function bodies of Python files owned by one selected leaf; "
            "shared files and other languages are not assessed.",
            "Valid checks are bounded evidence, never proof of semantic equivalence."])


API = '''export const hooks = [];
hooks.push(() => "started");
export function version() { return 1; }
'''


MORE = '''export function listed() { return 0; }
export const values = function* () { yield 1; };
'''


def recorded_index(files, nodes):
    """The rows of a structure index of ``files`` ({path: text}) as the tool records them, with ``nodes``
    ([(kind, qualified name, path, line, column)]): what code_index_fixture.load reads."""
    blank = {"decorators": None, "docstring": None, "is_abstract": 0, "is_async": 0, "is_exported": 0, "is_static": 0,
             "language": "javascript", "return_type": None, "signature": None, "type_parameters": None, "visibility": None,
             "table": "nodes", "end_line": 99, "end_column": 0}
    rows = [{"table": "project_metadata", "key": key, "value": value} for key, value in (
        ("index_files_accounted", str(len(files))), ("index_files_discovered", str(len(files))), ("index_state", "complete"),
        ("indexed_with_extraction_version", codegraph_tool.EXTRACTION_VERSION), ("indexed_with_version", codegraph_tool.VERSION))]
    rows += [{"table": "files", "path": name, "content_hash": hashlib.sha256(text.encode()).hexdigest(),
              "language": "javascript", "size": len(text), "node_count": 1, "errors": None, "generated": 0}
             for name, text in files.items()]
    rows += [{**blank, "id": "file:" + name, "kind": "file", "name": name.rsplit("/", 1)[-1], "qualified_name": name,
              "file_path": name, "start_line": 1, "start_column": 0} for name in files]
    rows += [{**blank, "id": "%s:%d" % (kind, number), "kind": kind, "name": qualified.rsplit("::", 1)[-1],
              "qualified_name": qualified, "file_path": name, "start_line": line, "start_column": column}
             for number, (kind, qualified, name, line, column) in enumerate(nodes)]
    return "".join(json.dumps(row) + "\n" for row in rows)


@unittest.skipUnless(shutil.which("git"), "git is not on PATH")
class StructureIndexTests(unittest.TestCase):
    """A plan that is bound to a structure index: the functions of a leaf's ES modules are the index's."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.state = base / "tree", base / "state"
        cases = [NODE or "node", "--test", "--test-reporter=junit", "--test-reporter-destination={junit_path}"]
        test = 'import test from "node:test";\nimport assert from "node:assert/strict";\n' \
               'import { hooks, version } from "../src/api.mjs";\n'
        for name, text in {
                "package.json": '{"name": "fixture", "type": "module", "private": true}\n', "src/api.mjs": API,
                "tests/start.test.mjs": test + 'test("starts", () => { assert.equal(hooks[0](), "started"); });\n',
                "tests/version.test.mjs": test + 'test("version", () => { assert.equal(version(), 1); });\n',
                # A second leaf: the index lists one of its two functions, the reader places the other.
                "src/more.mjs": MORE,
                "tests/more.test.mjs": 'import test from "node:test";\nimport assert from "node:assert/strict";\n'
                                       'import { values } from "../src/more.mjs";\n'
                                       'test("values", () => { assert.deepEqual([...values()], [1]); });\n'}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        # The index names the callback the module registers, which the reader does not take for a function of its own.
        (base / "index.jsonl").write_text(recorded_index({"src/api.mjs": API, "src/more.mjs": MORE}, [
            ("function", "<anonymous>", "src/api.mjs", 2, 11), ("function", "version", "src/api.mjs", 3, 7),
            ("function", "listed", "src/more.mjs", 1, 7)]))
        code_index_fixture.stored(self.state, self.root, index=code_index_fixture.load(base / "index.db", base / "index.jsonl"))
        self.manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Knock out a leaf of an indexed tree",
            "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                             {"id": "api", "label": "Api", "parent": "app", "required": True, "paths": ["src/api.mjs"]},
                             {"id": "more", "label": "More", "parent": "app", "paths": ["src/more.mjs"]}],
            "checks": [{"name": "more-values", "capabilities": ["more"], "argv": [*cases, "tests/more.test.mjs"]},
                       {"name": "api-start", "capabilities": ["api"], "argv": [*cases, "tests/start.test.mjs"]},
                       {"name": "api-version", "capabilities": ["api"], "argv": [*cases, "tests/version.test.mjs"]}]}
        bound = understanding.bind_understanding(self.root, self.manifest, state_root=self.state)
        self.assertEqual(bound["status"], "bound")
        self.plan = plan_capabilities(self.root, bound["manifest"], excluded=[])
        self.places = {"src/api.mjs": [(2, 11, "<anonymous>"), (3, 7, "version")], "src/more.mjs": [(1, 7, "listed")]}

    def test_the_index_a_plan_is_bound_to_is_found_in_a_store_and_read(self):
        roots = [str(self.state)]
        self.assertEqual(validity.structure_places(self.plan, roots), self.places)
        # A state without a store, and one that is none, are passed over.
        self.assertEqual(validity.structure_places(self.plan, [str(self.root), "/nowhere", *roots]), self.places)
        # The reader alone: no store named, a plan without a binding, a file that is not the one that was bound.
        unbound = plan_capabilities(self.root, self.manifest, excluded=[])
        other = {**self.plan, "inventory": {**self.plan["inventory"], "src/api.mjs": {"lines": 3, "sha256": "0" * 64}}}
        self.assertEqual([validity.structure_places(self.plan, None), validity.structure_places(self.plan, []),
                          validity.structure_places(unbound, roots)], [{}] * 3)
        self.assertEqual(validity.structure_places(other, roots), {"src/more.mjs": [(1, 7, "listed")]})
        # And an index that is not the one its receipt names, or cannot be opened.
        database = Path(codegraph_tool.stored_index(self.state, self.plan["understanding"]["source"])["db_path"])
        with patch.object(es_knockout, "index_places", side_effect=sqlite3.DatabaseError("file is not a database")):
            self.assertEqual(validity.structure_places(self.plan, roots), {})
        database.write_bytes(database.read_bytes() + b"more")
        self.assertEqual(validity.structure_places(self.plan, roots), {})

    def test_a_jobs_step_names_the_stores_of_its_state(self):
        # A job's directory in a controller's state: the knockouts of its steps look in that state's store.
        job = self.state / "jobs" / "job-1"
        job.mkdir(parents=True)
        (self.state / "registry.lock").write_text("")
        execution._save(job / "public.json", {"status": "running", "phase": "verifying", "events": []})
        self.assertIsNone(validity.STRUCTURE.get())
        with freeze._telling(SimpleNamespace(job_dir=job), "capture_baseline", stage="checks"):
            self.assertEqual(validity.STRUCTURE.get(), [str(self.state)])
            self.assertEqual(validity.structure_places(self.plan, validity.STRUCTURE.get()), self.places)
        self.assertIsNone(validity.STRUCTURE.get())

    @unittest.skipUnless(NODE, "node is not on PATH")
    def test_the_functions_of_a_bound_plan_are_the_index_s_and_a_pair_says_so(self):
        def matrix():
            return named(scoped.capture_capability_baseline(self.root, self.plan, allow_execution=True,
                                                            check_validation=POLICY, _require_readiness=False)["validity"]["matrix"])
        killed = {"outcome": "killed", "kill_kind": "behavior"}
        # No step named a store: the reader replaces the file's one function and names the callback, and the test
        # of the callback passes with the leaf knocked out in part.
        self.assertEqual(matrix(), {
            "more-values": {"more": {**killed, "failed_cases": ["values"], "functions_from": "reader"}},
            "api-start": {"api": {"outcome": "survived", "functions_from": "reader", "partly_knocked_out": True,
                                  "unreplaced": ["src/api.mjs:line 2 (arrow)"]}},
            "api-version": {"api": {**killed, "failed_cases": ["version"], "functions_from": "reader"}}})
        # With the store of the state the plan was bound in: the index's functions, the callback among them.
        token = validity.STRUCTURE.set([str(self.state)])
        try:
            found = matrix()
        finally:
            validity.STRUCTURE.reset(token)
        # A leaf of whose file the index lists one function and the reader places another says both.
        self.assertEqual(found, {
            "more-values": {"more": {**killed, "failed_cases": ["values"],
                                     "functions_from": "structure_index_and_reader"}},
            "api-start": {"api": {**killed, "failed_cases": ["starts"], "functions_from": "structure_index"}},
            "api-version": {"api": {**killed, "failed_cases": ["version"], "functions_from": "structure_index"}}})


# The validity record of the Python fixture of test_leaf_test_validity.LeafKnockoutTests (two leaves of one
# Python file each, four checks, the knockouts of the declared pairs), as main writes it: recorded there,
# twice with the same bytes, before ES modules could be knocked out.
MAIN_RECORD = (
    '{"assignment": {"core-cases": {"broken_by": ["core"], "cases": {"core::doubles": ["core"], "core::zero": ["core"]}, "declared": ["core"], "imported": '
    '["core"]}, "core-output": {"broken_by": ["core"], "declared": ["core"], "imported": []}, "extra-calls": {"broken_by": ["extra"], "declared": ["extra"]'
    ', "imported": ["extra"]}, "extra-weak": {"broken_by": [], "declared": ["extra"], "imported": []}}, "checks": {"core-cases": {"baseline_passed": true, '
    '"case_evidence": "available", "cases": {"errors": 0, "executed": 2, "failed": 0, "passed": 2, "skipped": 0}, "light": true, "mapping_warnings": [], "p'
    'rovenance": "unknown", "stability": "stable", "static_capabilities": ["core"]}, "core-output": {"baseline_passed": true, "case_evidence": "unavailable'
    '", "light": true, "mapping_warnings": ["mapping_without_static_evidence"], "provenance": "unknown", "stability": "stable", "static_capabilities": []},'
    ' "extra-calls": {"baseline_passed": true, "case_evidence": "unavailable", "light": true, "mapping_warnings": ["structure_coupled_test"], "provenance":'
    ' "unknown", "stability": "stable", "static_capabilities": ["extra"], "structure_symbols": ["extra.VALUE"]}, "extra-weak": {"baseline_passed": true, "c'
    'ase_evidence": "unavailable", "light": true, "mapping_warnings": ["mapping_without_static_evidence"], "provenance": "unknown", "stability": "stable", '
    '"static_capabilities": []}}, "issues": [{"capabilities": ["core"], "check": "core-output", "code": "mapping_without_static_evidence", "detail": "No te'
    'st source imports these leaves\' modules."}, {"capabilities": ["extra"], "check": "extra-calls", "code": "structure_coupled_test", "detail": "Test sour'
    'ces use private target names or assign target attributes."}, {"capabilities": ["extra"], "check": "extra-weak", "code": "mapping_without_static_eviden'
    'ce", "detail": "No test source imports these leaves\' modules."}, {"capabilities": ["extra"], "check": "extra-weak", "code": "check_not_discriminative"'
    ', "detail": "The check still passed when this leaf\'s functions were knocked out."}], "limitations": ["Knockouts replace function bodies of Python file'
    's owned by one selected leaf; shared files and other languages are not assessed.", "Valid checks are bounded evidence, never proof of semantic equival'
    'ence."], "matrix": {"core-cases": {"core": {"failed_cases": ["core::doubles", "core::zero"], "kill_kind": "behavior", "outcome": "killed"}}, "core-out'
    'put": {"core": {"kill_kind": "behavior", "outcome": "killed"}}, "extra-calls": {"extra": {"kill_kind": "behavior", "outcome": "killed"}}, "extra-weak"'
    ': {"extra": {"outcome": "survived"}}}, "policy": {"budget_seconds": 120, "coverage_exemptions": [], "design": true, "knockout_scope": "declared", "lig'
    'ht_seconds": 60, "max_workers": 4, "provenance_ref": null, "repetitions": 2, "runner_argv": null, "strict": true}}'
)
# The same fixture with a browser script, ``static/widget.js``, as a leaf of its own and a check of it that Node
# runs (it reads the file, as a documentation build does): as main writes it. The record is no longer this one in
# three places, which by_leaf states: the script's leaf is a leaf of JavaScript by its own source.
MAIN_RECORD_WITH_A_BROWSER_SCRIPT = (
    '{"assignment": {"core-cases": {"broken_by": ["core"], "cases": {"core::doubles": ["core"], "core::zero": ["core"]}, "declared": ["core"], "imported": '
    '["core"]}, "core-output": {"broken_by": ["core"], "declared": ["core"], "imported": []}, "extra-calls": {"broken_by": ["extra"], "declared": ["extra"]'
    ', "imported": ["extra"]}, "extra-weak": {"broken_by": [], "declared": ["extra"], "imported": []}, "widget-docs": {"broken_by": [], "declared": ["widge'
    't"], "imported": []}}, "checks": {"core-cases": {"baseline_passed": true, "case_evidence": "available", "cases": {"errors": 0, "executed": 2, "failed"'
    ': 0, "passed": 2, "skipped": 0}, "light": true, "mapping_warnings": [], "provenance": "unknown", "stability": "stable", "static_capabilities": ["core"'
    ']}, "core-output": {"baseline_passed": true, "case_evidence": "unavailable", "light": true, "mapping_warnings": ["mapping_without_static_evidence"], "'
    'provenance": "unknown", "stability": "stable", "static_capabilities": []}, "extra-calls": {"baseline_passed": true, "case_evidence": "unavailable", "l'
    'ight": true, "mapping_warnings": ["structure_coupled_test"], "provenance": "unknown", "stability": "stable", "static_capabilities": ["extra"], "struct'
    'ure_symbols": ["extra.VALUE"]}, "extra-weak": {"baseline_passed": true, "case_evidence": "unavailable", "light": true, "mapping_warnings": ["mapping_w'
    'ithout_static_evidence"], "provenance": "unknown", "stability": "stable", "static_capabilities": []}, "widget-docs": {"baseline_passed": true, "case_e'
    'vidence": "unavailable", "light": true, "mapping_warnings": ["mapping_without_static_evidence"], "provenance": "unknown", "stability": "stable", "stat'
    'ic_capabilities": []}}, "issues": [{"capabilities": ["core"], "check": "core-output", "code": "mapping_without_static_evidence", "detail": "No test so'
    'urce imports these leaves\' modules."}, {"capabilities": ["extra"], "check": "extra-calls", "code": "structure_coupled_test", "detail": "Test sources u'
    'se private target names or assign target attributes."}, {"capabilities": ["extra"], "check": "extra-weak", "code": "mapping_without_static_evidence", '
    '"detail": "No test source imports these leaves\' modules."}, {"capabilities": ["widget"], "check": "widget-docs", "code": "mapping_without_static_evide'
    'nce", "detail": "No test source imports these leaves\' modules."}, {"capabilities": ["extra"], "check": "extra-weak", "code": "check_not_discriminative'
    '", "detail": "The check still passed when this leaf\'s functions were knocked out."}, {"capabilities": ["widget"], "check": "widget-docs", "code": "lea'
    'f_knockout_not_assessable", "detail": "No knockout of this leaf\'s own source is possible; the check counts for it without dynamic evidence."}], "limit'
    'ations": ["Knockouts replace function bodies of Python files owned by one selected leaf; shared files and other languages are not assessed.", "Valid c'
    'hecks are bounded evidence, never proof of semantic equivalence."], "matrix": {"core-cases": {"core": {"failed_cases": ["core::doubles", "core::zero"]'
    ', "kill_kind": "behavior", "outcome": "killed"}}, "core-output": {"core": {"kill_kind": "behavior", "outcome": "killed"}}, "extra-calls": {"extra": {"'
    'kill_kind": "behavior", "outcome": "killed"}}, "extra-weak": {"extra": {"outcome": "survived"}}, "widget-docs": {"widget": {"outcome": "not_assessable'
    '", "reason": "no_exclusive_python_source"}}}, "policy": {"budget_seconds": 120, "coverage_exemptions": [], "design": true, "knockout_scope": "declared'
    '", "light_seconds": 60, "max_workers": 4, "provenance_ref": null, "repetitions": 2, "runner_argv": null, "strict": true}}'
)


@unittest.skipUnless(shutil.which("git"), "git is not on PATH")
class PythonRecordTests(unittest.TestCase):
    def test_the_record_of_a_python_project_is_the_one_main_writes(self):
        import test_leaf_test_validity as python
        fixture = python.LeafKnockoutTests("test_repeated_runs_case_reports_and_leaf_knockouts")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        record = fixture.baseline({**python.POLICY, "knockout_scope": "declared"})["validity"]
        self.assertEqual(json.dumps(record, sort_keys=True), MAIN_RECORD)

    @staticmethod
    def by_leaf(main):
        """Main's record of the project with a browser script, as it is now that a leaf is judged by its own
        language: the script's leaf is knocked out in its module, which its check (it reads the file) survives.
        So the pair is survived where it was not_assessable / no_exclusive_python_source, the check is said to
        be not discriminative where it was said to count without dynamic evidence, and the record says what was
        done to the modules. Nothing else of the record changes: the Python leaves are judged as they were."""
        record = json.loads(main)
        assert record["matrix"]["widget-docs"] == {"widget": {"outcome": "not_assessable", "reason": "no_exclusive_python_source"}}
        record["matrix"]["widget-docs"] = {"widget": {"outcome": "survived", "functions_from": "reader"}}
        record["issues"] = [
            {**issue, "code": "check_not_discriminative", "detail": "The check still passed when this leaf's functions were knocked out."}
            if (issue["code"], issue.get("check")) == ("leaf_knockout_not_assessable", "widget-docs") else issue
            for issue in record["issues"]]
        record["limitations"].append(validity.ES_BY_LEAF)
        return json.dumps(record, sort_keys=True)

    @unittest.skipUnless(NODE, "node is not on PATH")
    def test_a_python_project_with_a_browser_script_has_mains_record_but_for_the_leaf_that_is_the_script(self):
        import test_leaf_test_validity as python
        fixture = python.LeafKnockoutTests("test_repeated_runs_case_reports_and_leaf_knockouts")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        (fixture.root / "static").mkdir()
        (fixture.root / "static/widget.js").write_text("function show(value) { return String(value); }\nmodule.exports = { show };\n")
        fixture.manifest["capabilities"].append({"id": "widget", "label": "Widget", "parent": "app", "paths": ["static/widget.js"]})
        fixture.manifest["checks"].append({"name": "widget-docs", "capabilities": ["widget"], "argv": [
            NODE, "-e", "if (!require('fs').readFileSync('static/widget.js', 'utf8').includes('show')) process.exit(1)"]})
        fixture.commit("a browser script")
        record = fixture.baseline({**python.POLICY, "knockout_scope": "declared"})["validity"]
        self.assertEqual(json.dumps(record, sort_keys=True), self.by_leaf(MAIN_RECORD_WITH_A_BROWSER_SCRIPT))
        self.assertNotEqual(self.by_leaf(MAIN_RECORD_WITH_A_BROWSER_SCRIPT), MAIN_RECORD_WITH_A_BROWSER_SCRIPT)


if __name__ == "__main__":
    unittest.main()
