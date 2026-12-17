# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The slowdown of ES modules: what a JavaScript or TypeScript file is rewritten to, what is left and named,
and what a slowed file does when Node runs it."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import es_knockout, es_modules, es_slowdown

NODE = shutil.which("node")
# A node_modules directory that holds a TypeScript compiler (``typescript``), for the test that asks one.
MODULES = os.environ.get("NANOLIZE_TEST_NODE_MODULES")
TSC = Path(MODULES, "typescript", "lib", "tsc.js") if MODULES else None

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
  static async load() { return 1; }
  *walk() { yield 1; }
}
function outer() {
  "use strict";
  function inner() { return 1; }
  return inner;
}
export const provider = { start() { return 1; } };
export function nothing() {}
'''


def marks(path):
    mark = hashlib.sha256(path.encode()).hexdigest()[:8]
    return "__nanolize_slow_enter_" + mark + "()", "__nanolize_slow_exit_" + mark + "(__nanolize_started)"


def block(path, body, first=False):
    """What the statements ``body`` of a block become in the file ``path``."""
    enter, leave = marks(path)
    return "%s const __nanolize_started = %s; try {%s} finally { %s; } " % (" /* eslint-disable */" if first else "", enter, body, leave)


def returned(path, expression):
    """What an arrow's expression becomes in the file ``path``."""
    enter, leave = marks(path)
    return "{ const __nanolize_started = %s; try { return (%s); } finally { %s; } }" % (enter, expression, leave)


def lines_before_the_end(text):
    """The lines of a slowed file without what a slowdown adds at its end."""
    return text[:text.rindex("\n;var __nanolize_slow_state_")].splitlines()


def changed(text, path, **more):
    """{line: its text} of the lines a slowdown changed before the file's end, and what it answered."""
    found = es_slowdown.slow(text, path, **more)
    after = lines_before_the_end(found["text"]) if found["bodies"] else text.splitlines()
    return {index + 1: new for index, (old, new) in enumerate(zip(text.splitlines(), after)) if old != new}, found


class RewriteTests(unittest.TestCase):
    def test_every_body_is_put_into_a_try_and_nothing_else_of_the_file_changes(self):
        path = "src/shape.ts"
        lines, found = changed(TYPED, path)
        self.assertEqual(len(lines_before_the_end(found["text"])), len(TYPED.splitlines()))  # no line is added before the end
        # A block keeps its statements, inside the try, after its directives; an arrow's expression is returned
        # by a block. Signatures, declarations, the async function, the generators and the empty body are as they were.
        self.assertEqual(lines, {
            5: "export function over(a: any): any {%s}" % block(path, " return a; ", first=True),
            7: "export const arrow = (a: number) => %s;" % returned(path, "a + 1"),
            8: "export const record = (a: number) => %s;" % returned(path, "({ a })"),
            13: "  handler = (e: number) => {%s};" % block(path, " this.go(e); "),
            14: "  constructor(private readonly side: number) {%s}" % block(path, " other(side); "),
            15: "  get area(): number {%s}" % block(path, " return this.side ** 2; "),
            16: "  go(e: number) {%s}" % block(path, " return e; "),
            18: "  [Symbol.iterator]() {%s}" % block(path, " return [][Symbol.iterator](); "),
            23: '  "use strict"; const __nanolize_started = %s; try {' % marks(path)[0],
            24: "  function inner() {%s}" % block(path, " return 1; "),
            26: "} finally { %s; } }" % marks(path)[1],
            27: "export const provider = { start() {%s} };" % block(path, " return 1; ")})
        self.assertEqual(found["bodies"], 11)
        self.assertEqual(found["slowed"], [path + ":" + name for name in (
            "Shape::area", "Shape::constructor", "Shape::go", "Shape::handler", "arrow", "line 18", "line 27", "outer",
            "outer::inner", "over", "record")])
        # What could run and was left stands first, then what has no body, each by its own name (the two
        # signatures of one function once).
        self.assertEqual(found["unslowed"], [path + ":" + words for words in (
            "Shape::load (async)", "Shape::walk (generator)", "each (generator)", "later (async)", "Shape::name (declaration)",
            "ghost (declaration)", "over (overload)")])
        # What is added at the end: the file's variable and its three functions, named after the file.
        end = found["text"][len("\n".join(lines_before_the_end(found["text"]))):]
        mark = hashlib.sha256(path.encode()).hexdigest()[:8]
        self.assertRegex(end, r"\A\n\n;var __nanolize_slow_state_%s = __nanolize_slow_make_%s\(\);\n"
                              r"function __nanolize_slow_make_%s\(\) \{.*\}\nfunction __nanolize_slow_enter_%s\(\) \{.*\}\n"
                              r"function __nanolize_slow_exit_%s\(started = 0\) \{.*\}\n\Z" % ((mark,) * 5))
        self.assertNotEqual(es_slowdown.slow(TYPED, "src/other.ts")["text"], found["text"])
        # The reader reads the slowed file as it read the original, with the functions of the end.
        self.assertTrue(es_modules.read(found["text"], path)["complete"])
        self.assertTrue(es_slowdown.is_source("a.ts") and es_slowdown.among(["x.py", "a.mjs"]) and not es_slowdown.is_source("a.d.ts"))

    def test_the_finally_holds_the_call_and_nothing_else(self):
        # With a condition around the call, a TypeScript compiler no longer sees that a body which ends in a
        # switch over every case returns in each of them (TS2366, TS7027): the call itself asks whether the
        # function was the outermost one.
        found = es_slowdown.slow("export function f(a) { return a; }\nexport const g = (a) => a;\n", "src/f.js")
        text = "\n".join(lines_before_the_end(found["text"]))
        self.assertEqual(text.count("} finally { %s; } " % marks("src/f.js")[1]), 2)
        self.assertNotIn("finally { if", found["text"])
        self.assertIn("function __nanolize_slow_exit_%s(started = 0) { if (started < 0) { return; } " % hashlib.sha256(
            b"src/f.js").hexdigest()[:8], found["text"])

    def test_a_type_behind_an_arrows_expression_stays_inside_the_block(self):
        path = "src/x.ts"
        for line, expression in (
                ("export const a = () => make() as Map<string, Array<number>>;", "make() as Map<string, Array<number>>"),
                ("export const b = (x: unknown) => x as [string, number];", "x as [string, number]"),
                ("export const d = () => ({a: 1}) satisfies Record<string, number>;", "({a: 1}) satisfies Record<string, number>"),
                ("export const e = <T,>(x: T) => x as T extends string ? [T, T] : never;", "x as T extends string ? [T, T] : never"),
                ("export const q = () => tag<string, number>`select ${1}`;", "tag<string, number>`select ${1}`"),
                ("export const t = (flag: boolean) => flag ? (x: number): number => x + 1 : (x: number) => x - 1;",
                 "flag ? (x: number): number => x + 1 : (x: number) => x - 1")):
            lines, found = changed(line + "\n", path)
            head = line[:line.index("=> ") + 3]
            self.assertEqual((lines, found["unslowed"]), (
                {1: head + "/* eslint-disable */ " + returned(path, expression) + ";"}, []), line)
        # What the reader cannot end is left and named, as a knockout leaves it; the file's other functions are slowed.
        text = ("export const make = () => create<string, number>;\nexport function other() { return 1; }\n")
        lines, found = changed(text, path)
        self.assertEqual((sorted(lines), found["unslowed"], found["slowed"]), ([2], [path + ":make (undecided)"], [path + ":other"]))

    def test_an_arrow_that_is_a_type_or_whose_body_the_reader_does_not_end_is_left(self):
        # Each of these keeps a file from being broken. An arrow that is the type of a declared default export
        # (``declare export default (config: Config) => API``) is a declaration; one in the ``<...>`` of a type
        # (the bound of a method's second type parameter, in an object that is a value) is left and named.
        flow = ("// @flow\ndeclare export default (config: Config) => API;\nexport const api = {\n"
                "  method<A, F: (a: A) => A>(f: F): F { return f; },\n};\n")
        lines, found = changed(flow, "src/api.js")
        self.assertEqual(lines, {4: "  method<A, F: (a: A) => A>(f: F): F {%s}," % block("src/api.js", " return f; ", first=True)})
        self.assertEqual(found["unslowed"], ["src/api.js:line 4 (undecided)", "src/api.js:default (declaration)"])
        # An arrow whose expression is nothing (the reader ended it at once, at a colon) gets no block around nothing.
        found = es_slowdown.slow("const z = (a) => :\nexport function f() { return 1; }\n", "src/z.js")
        self.assertEqual((found["bodies"], found["unslowed"], found["text"].splitlines()[0]), (1, ["src/z.js:z (undecided)"], "const z = (a) => :"))
        # A block whose end is not where the reader says the body ends is left: nothing is written at an end
        # that is not the bracket's own. (No text is known that the reader reads so; here its answer is changed.)
        text = "export function f(a) { return a; }\nexport function g(a) { return a; }\n"
        read = es_modules._Module.read

        def shifted(module):
            record = read(module)
            record["functions"][0]["body_end"] -= 2
            return record
        with patch.object(es_modules._Module, "read", shifted):
            found = es_slowdown._plan(text, "src/f.js")
        self.assertEqual([(entry["name"], entry.get("why"), "edits" in entry) for entry in found["functions"]],
                         [("f", "undecided", False), ("g", None, True)])

    def test_an_arrow_that_is_the_middle_of_a_condition_ends_before_its_colon(self):
        # The reader ends an arrow's expression at a separator, a closing bracket or a line's end, and a colon is
        # none of them: for an arrow the index places in the middle of a condition it reads on to the statement's end.
        text = "export const pick = flag ? (a) => a + 1 : (a) => a - 1;\n"
        place = [(1, text.index("(a) => a + 1"), "pick")]
        lines, found = changed(text, "src/c.js", places=place)
        self.assertEqual(lines, {1: "export const pick = flag ? (a) => /* eslint-disable */ %s : (a) => a - 1;" % returned(
            "src/c.js", "a + 1")})
        self.assertEqual(found["bodies"], 1)
        module = es_modules._Module("x = (a) => b ? (c): T => c : d;\ny = a ? b : c;\n", "a.ts")
        colon = next(j for j in range(module.size) if module.P(j, ":") and module.N(j + 1, "d"))
        self.assertEqual(es_slowdown._conditional(module, colon - 1, colon + 1), colon)  # ``c : d``: the colon is no part of it
        first = next(j for j in range(module.size) if module.N(j, "b"))
        self.assertEqual(es_slowdown._conditional(module, first, colon + 1), colon + 2)  # a condition whole, with a typed arrow

    def test_an_async_function_and_a_generator_are_left_and_named(self):
        text = ("export async function a() { return 1; }\nexport const b = async (x) => x;\nexport const c = async x => { return x; };\n"
                "export function* d() { yield 1; }\nexport const e = function* () { yield 1; };\n"
                "export class K { async m() { return 1; } *g() { yield 1; } static async *both() { yield 1; } async() { return 2; } "
                "get() { return 3; } }\nexport const o = { async m() { return 1; }, *g() { yield 1; }, async: () => 4 };\n"
                "export async function outer() { function inner() { return 1; } return inner(); }\n")
        lines, found = changed(text, "src/a.mjs")
        # A method that is called ``async`` or ``get`` is a method; a function inside an async one is slowed.
        self.assertEqual(sorted(lines), [6, 7, 8])
        self.assertEqual(found["slowed"], ["src/a.mjs:K::async", "src/a.mjs:K::get", "src/a.mjs:line 7", "src/a.mjs:outer::inner"])
        self.assertEqual(found["unslowed"], ["src/a.mjs:" + words for words in (
            "K::both (generator)", "K::g (generator)", "K::m (async)", "a (async)", "b (async)", "c (async)", "d (generator)",
            "e (generator)", "line 7 (async)", "line 7 (generator)", "outer (async)")])
        self.assertEqual(lines[6].count("try {"), 2)
        self.assertIn("async: () => " + returned("src/a.mjs", "4"), lines[7])

    def test_an_async_function_or_a_generator_that_is_the_value_of_a_member_written_with_its_type_is_left(self):
        # ``name: (a: A) => Promise<void> = async (a) => {...}``: the type behind the colon reads as an arrow, with
        # no ``async`` and no ``*``. Taken for the function, the value was slowed: the mark was then held across
        # the wait (nothing of the leaf was slowed meanwhile) and stayed set after a generator that its consumer
        # left unfinished (nothing of the leaf was slowed for the rest of the program).
        forms = (
            ("a.ts", "m: (x: number) => Promise<number> = async (x) => x;", "async"),
            ("a.ts", "m: (x: number) => Promise<number> = async (x) => { await null; return x; };", "async"),
            ("a.ts", "private readonly m: () => Promise<void> = async () => { await null; };", "async"),
            ("a.ts", "static m: (x: number) => Promise<number> = async function (x) { return x; };", "async"),
            ("a.ts", "m: () => Generator<number> = function* () { yield 1; };", "generator"),
            ("a.ts", "m: () => AsyncGenerator<number> = async function* () { yield 1; };", "generator"),
            ("a.ts", "m: <T>(x: T) => Promise<T> = async (x) => x;", "async"),
            ("a.ts", "m?: () => Promise<void> = async () => { await null; };", "async"),
            ("a.ts", "m: ((x: number) => Promise<number>) | null = async (x) => x;", "async"),
            ("a.ts", "m: Handler = async (x) => x;", "async"),
            ("a.ts", "m = async (x: number): Promise<number> => x;", "async"),
            ("a.js", "m: (x: number) => Promise<number> = async (x) => { await null; return x; };", "async"),
            ("a.tsx", "m: (x: number) => Promise<number> = async (x) => { await null; return x; };", "async"))
        for path, member, why in forms:
            text = ("// @flow\n" if path == "a.js" else "") + "export class K {\n  %s\n}\n" % member
            line = text.splitlines().index("  " + member) + 1
            for places in (None, [(line, 2, "K::m")]):
                found = es_slowdown.slow(text, path, places)
                self.assertEqual((found["bodies"], found["text"], found["unslowed"]), (0, text, [path + ":K::m (" + why + ")"]),
                                 (member, places))
        found = es_slowdown.slow("export class K {\n  #m: () => Promise<void> = async () => { await null; };\n}\n", "a.ts")
        self.assertEqual((found["bodies"], found["unslowed"]), (0, ["a.ts:K::#m (async)"]))
        # The same members with a value that is neither are slowed, as the value of an object's property is,
        # whose arrow stands at the colon; an async one there is left.
        text = ("export class K {\n  m: (x: number) => number = (x) => x + 1;\n  n: () => void = function () { return; };\n}\n"
                "export const o = { m: (x: number) => x, n: (a: number) => (b: number) => a + b, later: async (x: number) => x };\n")
        found = es_slowdown.slow(text, "a.ts")
        self.assertEqual((found["bodies"], found["unslowed"]), (4, ["a.ts:line 5 (async)"]))
        self.assertEqual(found["slowed"], ["a.ts:K::m", "a.ts:K::n", "a.ts:line 5"])
        # An arrow that returns the assignment of an async arrow is not that arrow: of two arrows behind a colon,
        # the function is the one whose body the reader placed.
        found = es_slowdown.slow("let b;\nexport const o = { m: (a) => b = async () => a };\n", "a.js")
        self.assertEqual((found["bodies"], found["slowed"], found["unslowed"]), (1, ["a.js:line 2"], ["a.js:line 2 (async)"]))

    def test_a_text_that_is_slowed_already_is_left_and_named(self):
        # Slowed twice, an ES module would declare its three functions twice and not load: a name listed twice,
        # or a tree that was marked and is slowed afterwards.
        text = "export function f(a) { return a; }\n"
        once = es_slowdown.slow(text, "src/f.mjs", factor=0)
        again = es_slowdown.slow(once["text"], "src/f.mjs")
        self.assertEqual((once["bodies"], again["bodies"], again["text"], again["unslowed"]), (1, 0, once["text"], ["src/f.mjs (slowed)"]))
        # Under another path the names are others: that text is not this file's.
        self.assertGreater(es_slowdown.slow(once["text"], "src/g.mjs")["bodies"], 0)

    def test_a_file_of_many_functions_that_each_declare_one_is_read_in_its_time(self):
        # The bodies inside a block are looked up among the file's (sorted), not looked for by walking them all for
        # every function that declares one: 20,000 such functions took four minutes.
        class Sorted(list):
            def __iter__(self):
                raise AssertionError("the bodies of a file are looked up, not walked")
        text = "function f() { function g() { var g = 1; return g; } return g; }\nfunction h() { var g = 2; return g; }\n"
        module, record = es_modules._Module(text, "a.js"), es_modules._Module(text, "a.js").read()
        body = module.starts.index(text.index("{"))
        self.assertFalse(es_slowdown._redeclared(module, body, module.close[body], Sorted(sorted(es_knockout._bodies(module, record)))))
        text = "".join("export function f%d() { function inner%d() { var inner%d = 1; return inner%d; } return inner%d; }\n"
                       % ((number,) * 5) for number in range(300))
        found = es_slowdown.slow(text, "src/many.js")
        self.assertEqual((found["bodies"], found["unslowed"]), (600, []))
        # A ``var`` of the function's own name inside it is the inner function's; beside it, it is the block's.
        self.assertEqual(es_slowdown.slow("function f() { function g() { var g = 1; return g; } return g; }\n", "a.js")["bodies"], 2)
        self.assertEqual(es_slowdown.slow("function f() { function g() { return 1; } var g = 1; return g; }\n", "a.js")["unslowed"],
                         ["a.js:f (redeclared)"])

    def test_a_constructor_is_slowed_behind_its_super(self):
        path = "src/c.mjs"
        text = ("export class Base { constructor(a) { this.a = a; } }\n"
                "export class Child extends Base { constructor(a) { super(a); this.b = a; } }\n"
                "export class Bare extends Base { constructor(a) { super(a) } }\n"
                "export class Line extends Base {\n  constructor(a) {\n    super(a)\n    this.b = a\n  }\n}\n"
                "export class Branch extends Base { constructor(a) { if (a) { super(a); } else { super(0); } this.b = a; } }\n"
                "export class More extends Base { constructor(a) { super(a), (this.b = a); } go() { return 1; } }\n"
                "export class Late extends Base { constructor(a) { const b = a + 1; super(b); this.b = b; } }\n")
        lines, found = changed(text, path)
        enter, leave = marks(path)
        self.assertEqual(lines[1], "export class Base { constructor(a) {%s} }" % block(path, " this.a = a; ", first=True))
        # Nothing may stand in front of super(...): the try begins behind it, with a semicolon where the call has none.
        self.assertEqual(lines[2], "export class Child extends Base { constructor(a) { super(a);%s} }" % block(path, " this.b = a; "))
        self.assertEqual(lines[6], "    super(a); const __nanolize_started = %s; try {" % enter)
        self.assertEqual(lines[8], "  } finally { %s; } }" % leave)
        self.assertEqual(lines[12], "export class Late extends Base { constructor(a) { const b = a + 1; super(b);%s} }" % block(
            path, " this.b = b; "))
        # A constructor of super(...) alone has nothing to slow; one whose call stands in a branch, or goes on
        # as an expression, is left and named.
        self.assertEqual(sorted(lines), [1, 2, 6, 8, 11, 12])
        self.assertEqual(found["unslowed"], [path + ":Branch::constructor (super)", path + ":More::constructor (undecided)"])
        self.assertEqual(found["slowed"], [path + ":" + name for name in (
            "Base::constructor", "Child::constructor", "Late::constructor", "Line::constructor", "More::go")])

    def test_the_directives_of_a_block_stay_its_first_statements(self):
        path = "src/d.js"
        text = ("function a() { 'ngInject'; \"use strict\"\n  return 1 }\nfunction b() { \"use strict\" }\n"
                "function c() { \"use strict\"; return 2; }\nfunction d() { \"text\".length; return 3; }\n")
        lines, found = changed(text, path)
        enter, _ = marks(path)
        # Every statement that is a string alone is a directive; one without a semicolon gets it.
        self.assertEqual(lines[1], "function a() { 'ngInject'; \"use strict\"; /* eslint-disable */ const __nanolize_started = %s; try {" % enter)
        self.assertEqual(lines[4], "function c() { \"use strict\";%s}" % block(path, " return 2; "))
        self.assertEqual(lines[5], "function d() {%s}" % block(path, " \"text\".length; return 3; "))
        self.assertEqual((sorted(lines), found["bodies"], found["unslowed"]), ([1, 2, 4, 5], 3, []))  # b has nothing but its directive

    def test_a_body_that_a_block_would_not_parse_as_is_left_and_named(self):
        # A function's body may declare a function and a var of one name, and in a script two functions of one
        # name; a block may not, and the try is one.
        path = "src/r.js"
        text = ("function dup() { var inner = 1; function inner() {} return inner; }\n"
                "function two() { function t() { return 1; } function t() { return 2; } return t(); }\n"
                "function loop() { for (var i = 0, n = 3; i < n; i += 1) { call(i); } function n() {} }\n"
                "function pattern() { var { a, b: [c] } = source(); function c() {} return a; }\n"
                "function fine() { var a = 1; function b() { var b = 2; return b; } return a + b(); }\n"
                "function nested() { if (x) { var q = 1; } return function q() { return 1; }; }\n")
        lines, found = changed(text, path)
        self.assertEqual(found["unslowed"], [path + ":" + name + " (redeclared)" for name in ("dup", "loop", "pattern", "two")])
        # The functions inside them are slowed, and so is a body whose names only look alike.
        self.assertEqual(found["slowed"], [path + ":" + name for name in ("fine", "fine::b", "nested", "nested::q", "two::t")])
        self.assertIn("function dup() { var inner = 1; function inner() {} return inner; }", found["text"])

    def test_a_file_that_is_not_read_to_its_end_and_a_file_without_a_body_are_left_whole(self):
        broken = "export function a() { return `never closed; }\nexport function b() { return 1; }\n"
        self.assertEqual(es_slowdown.slow(broken, "src/broken.js"),
                         {"text": broken, "bodies": 0, "unslowed": ["src/broken.js (unread)"], "slowed": [], "reader": 0})
        types = "export interface Point { x: number }\nexport declare function at(p: Point): number;\nexport function no() {}\n"
        self.assertEqual(es_slowdown.slow(types, "src/types.ts"),
                         {"text": types, "bodies": 0, "unslowed": ["src/types.ts:at (declaration)"], "slowed": [], "reader": 0})
        # A rewritten text that the reader does not read as it read the original is not written.
        with patch.object(es_slowdown, "_OPEN", " var " + es_slowdown.STARTED + " = {enter}(); try {{ `"):
            self.assertEqual(es_slowdown.slow("export function f() { return 1; }\n", "src/f.js"),
                             {"text": "export function f() { return 1; }\n", "bodies": 0, "unslowed": ["src/f.js (unwritten)"],
                              "slowed": [], "reader": 0})
        for factor in (-1, float("inf"), float("nan"), "2", True, None):
            with self.assertRaises(ValueError, msg=repr(factor)):
                es_slowdown.slow("export function f() { return 1; }\n", "src/f.js", factor=factor)
        self.assertIn("owed = 2.5 * (passed - (", es_slowdown.slow("export function f() { return 1; }\n", "src/f.js", factor=2.5)["text"])

    def test_a_function_without_a_name_is_slowed_where_the_module_defines_it(self):
        script = ("export const api = { parse(s) { return JSON.parse(s); }, stringify: (o) => JSON.stringify(o) };\n"
                  "export const Button = memo((p) => p.label);\n"
                  "export const handler = wrap(function (x) { return x; });\n"
                  "module.exports = { helper(a) { return a; } };\n"
                  "exports.late = function () { return 1; };\n"
                  'app.get("/x", (req, res) => { res.end(); });\n'
                  "promise.then(function (v) { return v; });\n"
                  "export function named() { return [1].map((x) => x * 2); }\n")
        lines, found = changed(script, "src/api.mjs")
        # What a knockout replaces is what is slowed: the members of an object literal, a function a call keeps
        # and one that is assigned. A callback the module registers while it loads is named; one inside a slowed body is neither.
        self.assertEqual((sorted(lines), found["bodies"]), ([1, 2, 3, 4, 5, 8], 7))
        self.assertEqual(found["unslowed"], ["src/api.mjs:line 6 (arrow)", "src/api.mjs:line 7 (function)"])
        typed = ('export const api = { parse(s: string): number { return 1; }, stringify: (o: object) => "x" };\n'
                 "export type F = (x: number) => void;\n"
                 "export type G<T> = { cb: (x: T) => void };\n"
                 "export function on(cb: (x: number) => void, other: Array<(y: string) => void>): void { cb(1); }\n"
                 "interface Shape { area(): number; cb: (x: number) => void }\n"
                 "const options: { cb: (x: number) => void } = { cb: (x) => { use(x); } };\n")
        lines, found = changed(typed, "src/api.ts")
        self.assertEqual((sorted(lines), found["unslowed"]), ([1, 4, 6], []))
        for kept in ("export type F = (x: number) => void;", "export type G<T> = { cb: (x: T) => void };",
                     "interface Shape { area(): number; cb: (x: number) => void }", "const options: { cb: (x: number) => void } = "):
            self.assertIn(kept, found["text"])

    def test_in_a_file_the_leaf_shares_the_functions_of_its_exports_alone_are_slowed(self):
        text = ('import { helper } from "./helper";\nexport function mine(a) { return helper(a); }\n'
                "export const also = (a) => a + 1;\n"
                "export class Box { constructor(v) { this.v = v; } get twice() { return this.v * 2; } }\n"
                "export function theirs(a) { return a; }\nfunction inner() { return 1; }\nexport { inner as renamed };\n"
                'export { passed } from "./other";\nexport const DATA = [1];\n')
        lines, found = changed(text, "src/shared.ts", only=["mine", "Box", "renamed", "passed", "DATA", "absent"])
        self.assertEqual(sorted(lines), [2, 4, 6])
        self.assertEqual((found["bodies"], found["slowed"]), (4, [
            "src/shared.ts:Box::constructor", "src/shared.ts:Box::twice", "src/shared.ts:inner", "src/shared.ts:mine"]))
        self.assertEqual(found["unslowed"], ["src/shared.ts:DATA (no function)", "src/shared.ts:absent (no function)",
                                             "src/shared.ts:passed (no function)"])
        places = [(2, 7, "mine"), (5, 7, "theirs"), (4, 19, "Box::constructor")]
        self.assertEqual(es_slowdown.slow(text, "src/shared.ts", places, only=["mine", "Box"])["slowed"],
                         ["src/shared.ts:Box::constructor", "src/shared.ts:Box::twice", "src/shared.ts:mine"])


class IndexTests(unittest.TestCase):
    def test_the_functions_of_an_indexed_tree_are_the_index_s_and_what_the_reader_places_beside_them(self):
        text = ('export function add(a, b) { return a + b; }\nexport const gen = function* () { yield add(1, 2); };\n'
                'registry.on("x", () => add(1, 2));\nexport const api = { start() { return 1; } };\n')
        start = (4, text.splitlines()[3].index("start()"), "api::start")
        found = es_slowdown.slow(text, "src/a.mjs", places=[(1, 7, "add"), start, (3, 0, "registry")])
        self.assertEqual((found["bodies"], found["reader"]), (2, 0))
        self.assertEqual(found["slowed"], ["src/a.mjs:add", "src/a.mjs:api::start"])
        self.assertEqual(found["unslowed"], ["src/a.mjs:gen (generator)", "src/a.mjs:line 3 (arrow)", "src/a.mjs:registry (undecided)"])
        # Where the index lists none of them, every body is the reader's.
        self.assertEqual(es_slowdown.slow(text, "src/a.mjs", places=[])["reader"], 2)
        # A place of the index that starts behind ``async`` is an async function's all the same.
        text = "export async function a() { return 1; }\nexport const b = async (x) => x;\n"
        found = es_slowdown.slow(text, "src/b.mjs", places=[(1, text.index("function"), "a"), (2, text.splitlines()[1].index("(x)"), "b")])
        self.assertEqual((found["bodies"], found["unslowed"]), (0, ["src/b.mjs:a (async)", "src/b.mjs:b (async)"]))

    def test_a_member_the_index_calls_a_method_and_that_is_a_type_is_left(self):
        # Measured on two projects: a structure index lists a property whose type is a function type as a method
        # (2 of 195 files of one, 20 of 199 of the other); read from its name it is an arrow whose expression is
        # the type it returns, and a block written around that leaves a file that no longer parses.
        text = ("export type Launch = {\n  readonly release?: () => Promise<void>;\n  readonly name: string;\n};\n"
                "export interface Port { map: (failure: Failure) => Result }\n"
                "declare const ambient: { cb: (x: number) => void };\n"
                "export const table = [{ declare: true, cb: (x: number) => x + 1 }];\n"
                "export function real(a: number) { return a; }\n"
                "export type Handler = (value: number) => void;\n"
                "export const settings = { type: 1, declare: true, run: (x: number) => x };\n")
        lines = text.splitlines()
        places = [(2, 2, "Launch::release"), (5, lines[4].index("map"), "Port::map"), (6, lines[5].index("cb"), "ambient::cb"),
                  (7, lines[6].index("cb"), "table::cb"), (8, 7, "real"), (9, lines[8].index("(value"), "Handler"),
                  (10, lines[9].index("run"), "settings::run")]
        changed_lines, found = changed(text, "src/t.ts", places=places)
        # What stands in a type alias, in an interface or in a declaration is a type: left, and named as what only
        # declares. A name with a colon and an arrow that the reader does not read as a value, anywhere else, is
        # left and named as undecided. A property of an object that is a value is one, also behind properties
        # called ``type`` and ``declare``.
        self.assertEqual((sorted(changed_lines), found["slowed"], found["unslowed"]),
                         ([8, 10], ["src/t.ts:real", "src/t.ts:settings::run"],
                          ["src/t.ts:table::cb (undecided)", "src/t.ts:Handler (declaration)", "src/t.ts:Launch::release (declaration)",
                           "src/t.ts:Port::map (declaration)", "src/t.ts:ambient::cb (declaration)"]))
        # In a file without types such a member is a value, and is slowed.
        script = "export const table = [{ cb: (x) => x + 1 }];\n"
        self.assertEqual(es_slowdown.slow(script, "src/t.js", [(1, script.index("cb"), "table::cb")])["bodies"], 1)

    def test_a_member_of_a_class_that_is_written_with_its_type_is_read_as_the_reader_reads_it(self):
        # ``name: (a: A) => void = (a) => {...}``: read from its name, as a place of the index is, the arrow begins
        # in the type and its expression is ``void = (a) => {...}``. The reader's own reading of the member is the body.
        text = ("export class Store {\n  count = 0;\n  adjust: (\n    delta: number,\n  ) => void = (delta) => {\n"
                "    this.count += delta;\n  };\n  plain = (a: number) => a + this.count;\n}\n")
        places = [(3, 2, "Store::adjust"), (8, 2, "Store::plain")]
        lines, found = changed(text, "src/store.ts", places=places)
        self.assertEqual((found["bodies"], found["reader"], found["unslowed"]), (2, 0, []))
        self.assertEqual(lines[5], "  ) => void = (delta) => { /* eslint-disable */ const __nanolize_started = %s; try {" % marks("src/store.ts")[0])
        self.assertEqual(lines[7], "  } finally { %s; } };" % marks("src/store.ts")[1])
        self.assertEqual(lines[8], "  plain = (a: number) => %s;" % returned("src/store.ts", "a + this.count"))
        self.assertEqual(found["text"], es_slowdown.slow(text, "src/store.ts")["text"])


    def test_a_place_of_the_index_is_taken_only_where_the_reader_itself_finds_a_function(self):
        # Measured with the index of one project: it lists statements as functions (eleven ``if``, also ``for``
        # and ``switch``) and the function type of a parameter as a function. Read from such a place, a statement
        # is a method of that name and its block the body; the type is an arrow whose expression is the type it
        # returns. The first left a program that did not do what it did (the block's mark was the function's:
        # after one call nothing of the leaf was slowed), the second a file that no longer parsed.
        text = ("// @flow\nexport function visit(node: Node): number {\n  let total = work(1000);\n"
                "  if (node.deferred === null) {\n    total += work(1000);\n  }\n"
                "  for (const child of node.children) {\n    total += visit(child);\n  }\n"
                "  switch (node.kind) {\n    default: {\n      total += 1;\n    }\n  }\n  return total;\n}\n"
                "export const Dispatcher = {\n  useStore<T>(\n    subscribe: (() => void) => () => void,\n"
                "    getSnapshot: () => T,\n    getServerSnapshot?: () => T,\n  ): T {\n    return mount(subscribe, getSnapshot);\n  },\n"
                "  delete(key: string) {\n    return drop(key);\n  },\n};\n"
                "export async function load(): Promise<number> {\n  return 1;\n}\nexport function plain(): number {\n  return 2;\n}\n")
        lines = text.splitlines()

        def at(line, word):
            return (line, lines[line - 1].index(word))
        places = [(*at(2, "function"), "visit"), (*at(4, "if"), "visit::if"), (*at(7, "for"), "visit::for"),
                  (*at(10, "switch"), "visit::switch"), (*at(18, "useStore"), "Dispatcher::useStore"),
                  (*at(19, "(() => void)"), "Dispatcher::useStore::subscribe"), (*at(20, "() => T"), "Dispatcher::useStore::getSnapshot"),
                  (*at(21, "() => T"), "Dispatcher::useStore::getServerSnapshot"), (*at(25, "delete"), "Dispatcher::delete"),
                  (*at(29, "load"), "load"), (*at(32, "plain"), "plain")]
        changed_lines, found = changed(text, "src/hooks.js", places=places)
        # The function, the method and (placed at its name, behind ``export function``) the last function are
        # the reader's own: slowed. Every other place is left as it is and named.
        self.assertEqual(sorted(changed_lines), [2, 16, 22, 24, 32, 34])
        self.assertEqual(found["slowed"], ["src/hooks.js:Dispatcher::useStore", "src/hooks.js:plain", "src/hooks.js:visit"])
        self.assertEqual(found["unslowed"], [
            "src/hooks.js:Dispatcher::delete (undecided)", "src/hooks.js:Dispatcher::useStore::getServerSnapshot (undecided)",
            "src/hooks.js:Dispatcher::useStore::getSnapshot (undecided)", "src/hooks.js:Dispatcher::useStore::subscribe (undecided)",
            "src/hooks.js:load (async)", "src/hooks.js:visit::for (undecided)", "src/hooks.js:visit::if (undecided)",
            "src/hooks.js:visit::switch (undecided)"])
        self.assertEqual((found["bodies"], found["reader"]), (3, 0))
        # The same text with the reader alone: the same three bodies.
        self.assertEqual(es_slowdown.slow(text, "src/hooks.js")["text"], found["text"])
        # In a file without types a statement is none either.
        script = "export function visit(node) {\n  if (node.deferred === null) {\n    return 1;\n  }\n  return 2;\n}\n"
        found = es_slowdown.slow(script, "src/visit.mjs", [(1, 7, "visit"), (2, 2, "visit::if")])
        self.assertEqual((found["bodies"], found["unslowed"]), (1, ["src/visit.mjs:visit::if (undecided)"]))
        self.assertEqual(found["text"].splitlines()[1], "  if (node.deferred === null) {")


class TreeTests(unittest.TestCase):
    def test_a_tree_is_slowed_where_it_lies(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory)
            (tree / "src").mkdir()
            (tree / "src" / "a.js").write_bytes(b"export function a() {\r\n  return 1;\r\n}\r\n")
            (tree / "src" / "b.ts").write_text("export const b = (x: number) => x;\nexport function theirs() { return 2; }\n")
            (tree / "src" / "c.js").write_bytes(b"export const c = () => '\xff';\n")  # no UTF-8: left as it is, and said
            (tree / "src" / "types.ts").write_text("export interface P { x: number }\n")
            os.symlink(tree / "src" / "a.js", tree / "src" / "link.js")
            unslowed, slowed, mixed = [], [], []
            bodies = es_slowdown.slow_tree(tree, ["src/a.js", "src/b.ts", "src/c.js", "src/types.ts", "src/link.js", "src/absent.js"],
                                           placed={"src/a.js": []}, unslowed=unslowed, exports={"src/b.ts": ["b"]}, slowed=slowed,
                                           mixed=mixed, factor=3)
            self.assertEqual((bodies, unslowed, slowed, mixed), (2, ["src/c.js (unread)"], ["src/b.ts:b"], ["src/a.js"]))
            # The file's line ends stay what they are, and the factor is the file's own.
            self.assertRegex((tree / "src" / "a.js").read_bytes(), rb"\Aexport function a\(\) \{ /\* eslint-disable \*/ const "
                                                                   rb"__nanolize_started = \w+\(\); try \{\r\n  return 1;\r\n\} finally")
            self.assertIn(b"owed = 3.0 * (passed - (", (tree / "src" / "a.js").read_bytes())
            self.assertIn("export function theirs() { return 2; }", (tree / "src" / "b.ts").read_text())
            self.assertEqual((tree / "src" / "c.js").read_bytes(), b"export const c = () => '\xff';\n")
            # A leaf without a body that can be slowed: nothing is written.
            self.assertEqual(es_slowdown.slow_tree(tree, ["src/types.ts"]), 0)
            self.assertEqual((tree / "src" / "types.ts").read_text(), "export interface P { x: number }\n")


# The two clocks a slowed file reads (and the benchmark runner: test_es_bench), as a test moves them: no test
# of a rule waits for a machine. The time is a count of microseconds that goes on when the code under test
# says that it works (nanolizeTick) or that the process is held up (nanolizeHeld: seconds pass, no processor
# time), and by a quarter of a microsecond with every reading, which is what a reading takes and what ends
# a loop that waits for a clock. A module that loads this one first hands the clocks to everything it loads next.
CLOCK = """let micro = 5e6, held = 0, beside = 0, step = 0.25, readings = 0, every = 0, read = 0, broken = false;
globalThis.nanolizeTick = (microseconds) => { micro += microseconds; };
globalThis.nanolizeHeld = (microseconds) => { held += microseconds; };
// Processor time that another thread of the process uses meanwhile (the garbage collector's): no seconds pass.
globalThis.nanolizeBeside = (microseconds) => { beside += microseconds; };
// From now on the seconds that pass run ahead by a fifth of a millisecond at every nth reading of them.
globalThis.nanolizeHeldEvery = (n) => { every = n; };
// A clock that stands still: a reading takes no time.
globalThis.nanolizeStuck = (stuck) => { step = stuck ? 0 : 0.25; };
// A clock that cannot be read: a reading of the seconds throws.
globalThis.nanolizeBroken = (now) => { broken = now; };
// The time, read without moving it: the processor's microseconds, the ones that passed, and how often a
// clock was read.
globalThis.nanolizeClock = () => ({ processor: micro + beside, passed: micro + held, read });
performance.now = () => {
  if (broken) throw new Error("no clock");
  micro += step;
  read += 1;
  readings += 1;
  if (every && readings % every === 0) held += 200;
  return (micro + held) / 1000;
};
process.cpuUsage = () => { micro += step; read += 1; return { user: micro + beside, system: 0 }; };
"""
# A leaf whose functions say how long they work, in every form a function has.
LEAF = """export function work(n) { nanolizeTick(n); return n * 2; }
export const twice = (n) => work(n) + work(n);
export class Box {
  constructor(v) { this.v = work(v); }
  get value() { return this.v; }
  static of(v) { return new Box(v); }
}
export class Child extends Box {
  constructor(v) { super(v); this.more = work(v); }
}
export function fails(n) { work(n); throw new Error("as written"); }
export function* each(n) { for (let i = 0; i < n; i += 1) yield work(1000); }
export async function later(n) { return work(n); }
export function deep(n) { return n > 0 ? deep(n - 1) + 1 : 0; }
export function waits(n, held) { nanolizeTick(n); nanolizeHeld(held); return n; }
export function allocates(n, beside) { nanolizeTick(n); nanolizeBeside(beside); return n; }
export function visit(node) {
  let total = work(1000);
  if (node.deferred === null) {
    total += work(1000);
  }
  return total;
}
export function nothing() { return 1; }
export const TABLE = [work(10), twice(10)];
"""
OTHER = """import { work } from "./leaf.mjs";
export function elsewhere(n) { nanolizeTick(n); return n; }
export function calls(n) { return work(n) + elsewhere(n); }
"""
# What each call of the leaf did to the clocks and to the records of the slowed files: {name: {"processor",
# "passed" (microseconds), "threw", "files": {path: {"entered", "outermost", "owed"} by how much each grew}}}.
PROBE = """import "./clock.mjs";
const leaf = await import("./leaf.mjs");
const other = await import("./other.mjs");
const shared = () => globalThis.__nanolize_slowdown;
function records() {
  const found = {};
  for (const [path, own] of Object.entries(shared() ? shared().files : {})) {
    found[path] = { entered: own.entered, outermost: own.outermost, owed: own.owed };
  }
  return found;
}
function seen(run) {
  const before = nanolizeClock(), counted = records();
  let threw = null;
  try { run(); } catch (error) { threw = error.message; }
  const after = nanolizeClock(), files = {};
  for (const [path, now] of Object.entries(records())) {
    files[path] = {};
    for (const key of Object.keys(now)) files[path][key] = Math.round(100 * (now[key] - (counted[path] ? counted[path][key] : 0))) / 100;
  }
  return { processor: Math.round(100 * (after.processor - before.processor)) / 100,
           passed: Math.round(100 * (after.passed - before.passed)) / 100, read: after.read - before.read, threw, files };
}
const loaded = records();
const calls = {
  work: seen(() => leaf.work(10000)),
  short: seen(() => leaf.work(600)),
  small: seen(() => leaf.work(30)),
  twice: seen(() => leaf.twice(5000)),
  box: seen(() => leaf.Box.of(10000).value),
  child: seen(() => new leaf.Child(5000)),
  fails: seen(() => leaf.fails(10000)),
  each: seen(() => [...leaf.each(3)]),
  deep: seen(() => leaf.deep(2000)),
  nothing: seen(() => leaf.nothing()),
  held: seen(() => leaf.waits(5000, 20000)),
  held_short: seen(() => leaf.waits(300, 400)),
  threads: seen(() => leaf.allocates(5000, 3000)),
  visit: seen(() => leaf.visit({ deferred: null })),
  after_visit: seen(() => leaf.work(1000)),
  tenth: seen(() => leaf.work(0.1)),
  tenths: seen(() => { for (let index = 0; index < 100; index += 1) leaf.work(0.1); }),
  elsewhere: seen(() => other.elsewhere(10000)),
  calls: seen(() => other.calls(5000)),
};
nanolizeHeldEvery(4);
calls.held_while_spending = seen(() => leaf.work(600));
nanolizeHeldEvery(0);
nanolizeStuck(true);
calls.stuck = seen(() => leaf.work(600));
calls.stuck_small = seen(() => leaf.work(30));
nanolizeStuck(false);
calls.after = seen(() => leaf.work(10000));
// Work outside the leaf between the last reading of the processor's clock and a long call.
nanolizeTick(80);
calls.after_a_while = seen(() => leaf.work(5000));
// A clock that throws when a function of the leaf is entered.
nanolizeBroken(true);
calls.broken = seen(() => leaf.work(1000));
nanolizeBroken(false);
calls.after_broken = seen(() => leaf.work(1000));
// Calls that are faster than an empty one was when the program measured it (here: the clock stands still).
nanolizeStuck(true);
for (let index = 0; index < 100; index += 1) leaf.nothing();
nanolizeStuck(false);
calls.after_credit = seen(() => leaf.work(3));
// The clocks replaced after the slowed files took them (fake timers that a test turns on).
const taken = [performance.now, process.cpuUsage];
performance.now = () => 0;
process.cpuUsage = () => ({ user: 0, system: 0 });
calls.replaced = seen(() => leaf.work(10000));
[performance.now, process.cpuUsage] = taken;
// Code that gives the clocks a ``call`` of its own after the slowed files took them.
const forged = [performance.now, process.cpuUsage];
performance.now.call = () => 0;
process.cpuUsage.call = () => ({ user: 0, system: 0 });
calls.forged = seen(() => leaf.work(10000));
delete forged[0].call;
delete forged[1].call;
// The least that the two readings of a call take, lower than their average, as on a real machine.
const measured = shared() ? shared().least : 0;
if (shared()) shared().least = 0.05;
calls.from_the_least = seen(() => leaf.work(10));
calls.from_the_average = seen(() => leaf.work(0.1));
if (shared()) shared().least = measured;
const values = {
  work: leaf.work(1000), twice: leaf.twice(1000), box: leaf.Box.of(1000).value, child: new leaf.Child(1000).more,
  each: [...leaf.each(3)].length, later: await leaf.later(1000), deep: leaf.deep(2000), table: leaf.TABLE,
  calls: other.calls(1000),
};
const state = shared();
console.log(JSON.stringify({ calls, values, loaded, state: state ? {
  active: state.active, cost: state.cost, inside: state.inside, least: state.least, keys: Object.keys(state).sort(),
  files: Object.fromEntries(Object.entries(state.files).map(([path, own]) => [path, { factor: own.factor, keys: Object.keys(own).sort() }])),
} : null }));
"""
# The one test that reads the machine's clocks: a module as it is and slowed, in one process.
REAL = """import { work as plain } from "./plain.mjs";
import { work as slowed } from "./slowed.mjs";
function least(run, calls) {
  let best = Infinity;
  for (let index = 0; index < calls; index += 1) {
    const used = process.cpuUsage();
    run();
    const after = process.cpuUsage(used);
    best = Math.min(best, after.user + after.system);
  }
  return best;
}
const N = 400000;
plain(N);
slowed(N);
// The same work five times over: on a machine that is not busy the five agree.
const same = [];
for (let index = 0; index < 5; index += 1) same.push(least(() => plain(N), 5));
console.log(JSON.stringify({ spread: Math.max(...same) / Math.min(...same) - 1, plain: least(() => plain(N), 15),
                             slowed: least(() => slowed(N), 15) }));
"""
WORK = "export function work(n) { let s = 0; for (let i = 0; i < n; i += 1) s += Math.sqrt(i) % 7; return s; }\n"
MAX_SPREAD = 0.05  # the same work varies by more on a machine that is busy: its clocks then say little


def busy(spread):
    """Why a test that reads the machine's clocks says nothing now, or None: the same work, measured five
    times over, differed by more than MAX_SPREAD."""
    return None if spread <= MAX_SPREAD else (
        "the machine is busy: the same work took %d per cent more processor time in one of five measurements" % round(100 * spread))


@unittest.skipUnless(NODE, "needs a node on PATH")
class SlowedModuleTests(unittest.TestCase):
    """A slowed module under Node, with clocks the test moves (CLOCK): what a slowdown did is read from the
    records the slowed files keep and from the time the clocks were moved by, never from a machine's time."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name, text in (("clock.mjs", CLOCK), ("leaf.mjs", LEAF), ("other.mjs", OTHER), ("probe.mjs", PROBE)):
            (self.root / name).write_text(text)

    def probe(self):
        run = subprocess.run([NODE, "probe.mjs"], cwd=self.root, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    def near(self, value, expected, within=6):
        self.assertTrue(abs(value - expected) <= within, (value, expected))

    def test_a_slowed_module_does_what_it_did_and_the_time_of_its_functions_is_spent_once_more(self):
        intact = self.probe()
        self.assertIsNone(intact["state"])
        self.assertEqual({name: call["processor"] for name, call in intact["calls"].items() if name in ("work", "twice", "calls")},
                         {"work": 10000, "twice": 10000, "calls": 10000})
        unslowed = []
        self.assertEqual(es_slowdown.slow_tree(self.root, ["leaf.mjs"], unslowed=unslowed), 12)
        self.assertEqual(unslowed, ["leaf.mjs:each (generator)", "leaf.mjs:later (async)"])
        slowed = self.probe()
        # Every value is what it was: what a function returns and throws, a constructor's fields, a generator's
        # items, an async function's promise, a recursion two thousand deep, and what the module made while it loaded.
        self.assertEqual(slowed["values"], intact["values"])
        self.assertEqual([slowed["calls"][name]["threw"] for name in ("work", "fails")], [None, "as written"])
        calls = {name: {**call, **call["files"]["leaf.mjs"]} for name, call in slowed["calls"].items()}
        # A function of the leaf is entered once, as the outermost one, and the time it worked is spent once
        # more: twice the processor time. So is a constructor, and a function that throws.
        for name, worked in (("work", 10000), ("box", 10000), ("fails", 10000), ("after", 10000)):
            self.near(calls[name]["owed"], worked)
            self.near(calls[name]["processor"], 2 * worked)
        self.assertEqual([(calls[name]["entered"], calls[name]["outermost"]) for name in ("work", "fails", "after")], [(1, 1), (2, 1), (1, 1)])
        # A static method that makes an instance, and the getter that is read of it afterwards: four functions
        # entered, the method and the getter each an outermost call.
        self.assertEqual((calls["box"]["entered"], calls["box"]["outermost"]), (4, 2))
        # Functions of the leaf that call each other are slowed once and not once for each: three functions
        # entered, one of them the outermost, and the time of the two inner ones spent once.
        self.assertEqual((calls["twice"]["entered"], calls["twice"]["outermost"]), (3, 1))
        self.near(calls["twice"]["owed"], 10000)
        self.near(calls["twice"]["processor"], 20000)
        # A constructor is marked behind its super(...): the constructor it extends and its own statements are
        # two outermost calls, each with the function it calls.
        self.assertEqual((calls["child"]["entered"], calls["child"]["outermost"]), (4, 2))
        self.near(calls["child"]["owed"], 10000)
        # A generator is not marked, and the functions it calls are: each of its three items is an outermost call.
        self.assertEqual((calls["each"]["entered"], calls["each"]["outermost"]), (3, 3))
        self.near(calls["each"]["owed"], 3000)
        # A recursion is entered two thousand and one times and is one outermost call.
        self.assertEqual((calls["deep"]["entered"], calls["deep"]["outermost"]), (2001, 1))
        # A call of less than a millisecond is spent again as one of ten is, a small one too.
        self.near(calls["short"]["owed"], 600, 3)
        self.near(calls["short"]["processor"], 1200)
        self.near(calls["small"]["owed"], 30, 3)
        self.near(calls["small"]["processor"], 60)
        # Marking a call costs what the program measured once (two readings of the clock, here), and of that the
        # part between the two readings (one reading, here) is no time of the call: a function that does nothing
        # owes nothing.
        self.assertTrue(0.4 <= slowed["state"]["cost"] <= 0.8, slowed["state"])
        self.near(slowed["state"]["inside"], 0.25, 0.001)
        self.near(slowed["state"]["least"], 0.25, 0.001)
        # The readings of a real clock do not always take the same: with their least a fifth of a microsecond
        # under their average, a call that did work of its own (more than that difference) is counted from the
        # least, and one that did not, from the average.
        self.near(calls["from_the_least"]["owed"], 10.2, 0.02)
        self.near(calls["from_the_average"]["owed"], 0.1, 0.02)
        self.assertEqual((calls["nothing"]["entered"], calls["nothing"]["outermost"], calls["nothing"]["owed"]), (1, 1, 0))
        self.assertLess(calls["nothing"]["processor"], 2)
        # A call owes its own time, however short, and nothing less for what marking it costs: a tenth of a
        # microsecond. What is owed is spent when a microsecond is owed (spending takes readings of a clock,
        # each as long as such a call): not by the one call, and by a hundred of them together.
        self.near(calls["tenth"]["owed"], 0.1, 0.02)
        self.near(calls["tenth"]["processor"], 0.1 + 0.5, 0.02)  # its own time and the two readings of its marking
        self.near(calls["tenths"]["owed"], 10, 0.5)
        self.assertTrue(8.5 <= calls["tenths"]["processor"] - 100 * (0.1 + 0.5) <= 14, calls["tenths"])
        # The clocks were taken once and bound: code that gives them a ``call`` of its own changes nothing.
        self.near(calls["forged"]["owed"], 10000)
        self.near(calls["forged"]["processor"], 20000)
        # Another module's own work is not slowed, and where it calls the leaf, the leaf's share is.
        self.assertEqual((calls["elsewhere"]["entered"], calls["elsewhere"]["owed"], calls["elsewhere"]["processor"]), (0, 0, 10000))
        self.near(calls["calls"]["owed"], 5000)
        self.near(calls["calls"]["processor"], 15000)
        # What the module ran of its own functions while it was loaded was marked as any call is.
        self.assertEqual((slowed["loaded"]["leaf.mjs"]["entered"], slowed["loaded"]["leaf.mjs"]["outermost"]), (4, 2))
        # The mark is off after a function that threw, and the program's slowed files share one object.
        self.assertEqual(slowed["state"]["active"], False)
        self.assertEqual(slowed["state"]["keys"], ["active", "cost", "cpu", "cpuAt", "debt", "files", "inside", "least", "spend", "wall", "wallAt"])
        self.assertEqual(slowed["state"]["files"], {"leaf.mjs": {"factor": 1, "keys": ["entered", "factor", "outermost", "owed", "shared"]}})

    def test_the_time_is_processor_time_and_is_spent_as_processor_time(self):
        self.assertEqual(es_slowdown.slow_tree(self.root, ["leaf.mjs"]), 12)
        calls = {name: {**call, **call["files"]["leaf.mjs"]} for name, call in self.probe()["calls"].items()}
        # The processor time of a long call is the process's, on all its threads: while a call worked for five
        # milliseconds, the collector worked for three beside it, and eight are spent again. On the clock a
        # benchmark runner reads, the call is twice as long. (Counted by the call's own thread at most, a call of
        # 17 ms that built 100,000 objects was 1.31 times as long on the processor clock, which decided.)
        self.near(calls["threads"]["owed"], 8000)
        self.near(calls["threads"]["processor"], 16000)
        self.near(calls["threads"]["passed"], 13000)
        # A call during which the process was held up for twenty milliseconds worked for five: five are spent again.
        self.assertTrue(24990 <= calls["held"]["passed"] - calls["held"]["owed"] <= 25010, calls["held"])
        self.near(calls["held"]["owed"], 5000)
        self.near(calls["held"]["processor"], 10000)
        # Below a millisecond a call is timed by the seconds that pass, its wait with it.
        self.near(calls["held_short"]["owed"], 700, 3)
        # What a call owes is spent as processor time: the seconds that pass run ahead here (every fourth
        # reading of them, by a fifth of a millisecond, as for a process that is held up now and then), and the
        # processor still works for as long as the call owes. (Spent by the seconds that pass, it worked for a
        # few microseconds: seen where eight processes shared a machine, as 1.7 times a function's time for twice.)
        owed = calls["held_while_spending"]["owed"]
        self.assertTrue(590 <= owed <= 1010, calls["held_while_spending"])
        self.near(calls["held_while_spending"]["processor"], 600 + owed)
        # A clock that stands still ends the loop that waits for it, after fifty readings for each microsecond
        # owed and a thousand more, and the next call is slowed as any. So does the loop of a small debt, which
        # waits for the seconds: after five hundred readings for each microsecond and a thousand more.
        self.near(calls["stuck"]["owed"], 600, 3)
        self.assertEqual(calls["stuck"]["processor"], 600)
        self.assertTrue(30000 <= calls["stuck"]["read"] <= 31100, calls["stuck"])
        self.near(calls["stuck_small"]["owed"], 30, 1)
        self.assertTrue(15000 <= calls["stuck_small"]["read"] <= 16100, calls["stuck_small"])
        self.near(calls["after"]["processor"], 20000)
        # The processor time of a long call is counted from its entry: what the process used between the last
        # reading of that clock and the entry (eighty microseconds of another module's work) is not the call's.
        self.near(calls["after_a_while"]["owed"], 5000, 3)
        # The mark is set after the clock was read: a clock that throws at the entry leaves no mark behind,
        # and the next call is slowed.
        self.assertEqual((calls["broken"]["threw"], calls["broken"]["outermost"], calls["broken"]["owed"]), ("no clock", 0, 0))
        self.near(calls["after_broken"]["owed"], 1000, 3)
        # A call that was faster than an empty one owes less than nothing, which is taken off what later calls
        # owe: a microsecond at most, however many such calls there were. Of the three microseconds the next
        # call owes, two are spent.
        self.near(calls["after_credit"]["owed"], 3, 0.02)
        self.assertTrue(5 <= calls["after_credit"]["processor"] <= 6.5, calls["after_credit"])
        # The clocks are taken once: replaced afterwards (a test's fake timers), they replace nothing here.
        self.near(calls["replaced"]["owed"], 10000)

    def test_the_slowed_files_of_one_program_share_the_mark_and_a_factor_is_the_files_own(self):
        # Both files are slowed now, one to twice its time and one to four times.
        self.assertEqual(es_slowdown.slow_tree(self.root, ["leaf.mjs"]), 12)
        self.assertEqual(es_slowdown.slow_tree(self.root, ["other.mjs"], factor=3), 2)
        seen = self.probe()
        self.assertEqual({path: own["factor"] for path, own in seen["state"]["files"].items()}, {"leaf.mjs": 1, "other.mjs": 3})
        calls = seen["calls"]
        self.near(calls["work"]["files"]["leaf.mjs"]["owed"], 10000)
        self.near(calls["work"]["processor"], 20000)
        self.near(calls["elsewhere"]["files"]["other.mjs"]["owed"], 30000)
        self.near(calls["elsewhere"]["processor"], 40000)
        # A function of one file that calls one of the other: both are entered, the first is the outermost, and
        # the time of the whole call is spent by the first one's factor, once.
        both = calls["calls"]["files"]
        self.assertEqual((both["other.mjs"]["entered"], both["other.mjs"]["outermost"]), (2, 1))
        self.assertEqual((both["leaf.mjs"]["entered"], both["leaf.mjs"]["outermost"], both["leaf.mjs"]["owed"]), (1, 0, 0))
        self.near(both["other.mjs"]["owed"], 30000)
        self.near(calls["calls"]["processor"], 40000)

    def test_with_a_factor_of_zero_the_functions_are_marked_and_nothing_is_spent(self):
        # The original, marked (mark_tree): the same text around every body as in a slowed tree, and no time spent
        # again. It is what a slowed tree is compared with.
        intact = self.probe()
        original = (self.root / "leaf.mjs").read_text()
        unslowed, slowed = [], []
        self.assertEqual(es_slowdown.mark_tree(self.root, ["leaf.mjs"], unslowed=unslowed, exports={"leaf.mjs": ["work"]}, slowed=slowed), 1)
        self.assertEqual((unslowed, slowed), ([], ["leaf.mjs:work"]))
        (self.root / "leaf.mjs").write_text(original)
        self.assertEqual(es_slowdown.mark_tree(self.root, ["leaf.mjs"]), 12)
        text = (self.root / "leaf.mjs").read_text()
        self.assertIn("owed = 0.0 * (passed - (", text)
        (self.root / "leaf.mjs").write_text(original)
        self.assertEqual(es_slowdown.slow_tree(self.root, ["leaf.mjs"]), 12)
        self.assertEqual((self.root / "leaf.mjs").read_text().replace("1.0 * (", "0.0 * (").replace("factor: 1.0", "factor: 0.0"), text)
        (self.root / "leaf.mjs").write_text(text)
        # A tree that is marked is not slowed afterwards: its files are left, and named.
        unslowed = []
        self.assertEqual((es_slowdown.slow_tree(self.root, ["leaf.mjs"], unslowed=unslowed), unslowed), (0, ["leaf.mjs (slowed)"]))
        marked = self.probe()
        self.assertEqual(marked["values"], intact["values"])
        self.assertEqual(marked["state"]["files"]["leaf.mjs"]["factor"], 0)
        for name in ("work", "twice", "box", "child", "fails", "held", "calls", "threads"):
            call = marked["calls"][name]
            self.assertGreaterEqual(call["files"]["leaf.mjs"]["outermost"], 1, name)
            self.assertEqual(call["files"]["leaf.mjs"]["owed"], 0, name)
            self.near(call["processor"], intact["calls"][name]["processor"])

    def test_a_file_slowed_with_the_places_of_an_index_does_what_it_did_and_a_statement_is_no_function(self):
        # A place of the index at a statement (``if (...) {`` listed as a function called ``if``) is not taken, so
        # the function around it is slowed as with the reader alone.
        place = (LEAF.splitlines().index("  if (node.deferred === null) {") + 1, 2, "visit::if")
        unslowed = []
        self.assertEqual(es_slowdown.slow_tree(self.root, ["leaf.mjs"], placed={"leaf.mjs": [place]}, unslowed=unslowed), 12)
        self.assertEqual(unslowed, ["leaf.mjs:each (generator)", "leaf.mjs:later (async)", "leaf.mjs:visit::if (undecided)"])
        calls = {name: {**call, **call["files"]["leaf.mjs"]} for name, call in self.probe()["calls"].items()}
        self.assertEqual((calls["visit"]["entered"], calls["visit"]["outermost"]), (3, 1))
        self.near(calls["visit"]["owed"], 2000)
        self.near(calls["after_visit"]["owed"], 1000)

    def test_a_block_inside_a_slowed_function_that_is_taken_for_a_body_cannot_take_the_functions_mark(self):
        # The second safeguard, should a block that is no function's body ever be taken for one: the local that
        # keeps a function's start is a constant of its block. (As a ``var`` it was the function's own variable:
        # the block set it to -1, the function's ``finally`` then took no mark off, and after one call nothing of
        # the leaf was slowed.) Here the rule for places is taken out, and the block is wrapped as it was.
        def as_before(module, places, reads, typed):
            return [(name, es_knockout._found(module, module.starts.index(module.lines[line - 1] + column)), None)
                    for line, column, name in places]
        place = (LEAF.splitlines().index("  if (node.deferred === null) {") + 1, 2, "visit::if")
        with patch.object(es_knockout, "_indexed", as_before):
            self.assertEqual(es_slowdown.slow_tree(self.root, ["leaf.mjs"], placed={"leaf.mjs": [place]}), 13)
        self.assertIn("  if (node.deferred === null) { const __nanolize_started = ", (self.root / "leaf.mjs").read_text())
        seen = self.probe()
        calls = {name: {**call, **call["files"]["leaf.mjs"]} for name, call in seen["calls"].items()}
        self.assertEqual((calls["visit"]["entered"], calls["visit"]["outermost"]), (4, 1))
        self.near(calls["visit"]["owed"], 2000)
        self.near(calls["after_visit"]["owed"], 1000)  # the mark was taken off: the next call is slowed
        self.assertEqual(seen["state"]["active"], False)

    def test_on_the_machines_own_clocks_a_slowed_function_uses_more_processor_time(self):
        # The one test of this module that reads a machine's clocks: the same function as it is and slowed, in
        # one process, the least of fifteen calls of each on the processor's clock, and a wide bound to one
        # side. Where the same work, measured five times over, does not agree with itself, it says nothing.
        (self.root / "plain.mjs").write_text(WORK)
        (self.root / "slowed.mjs").write_text(WORK)
        (self.root / "real.mjs").write_text(REAL)
        self.assertEqual(es_slowdown.slow_tree(self.root, ["slowed.mjs"]), 1)
        run = subprocess.run([NODE, "real.mjs"], cwd=self.root, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        seen = json.loads(run.stdout)
        if busy(seen["spread"]):
            self.skipTest(busy(seen["spread"]))
        self.assertGreater(seen["slowed"], 1.3 * seen["plain"], seen)

    def test_a_slowed_file_of_every_form_is_one_node_reads(self):
        for name, text in (("typed.mjs", LEAF), ("script.cjs", "function a() { 'x'; \"use strict\"\n  return 1 }\n"
                                                              "class K extends Object { constructor() { super()\n this.a = a() } }\n"
                                                              "const pick = (f) => f ? (x) => x + 1 : (x) => x - 1;\n"
                                                              "module.exports = { a, K, pick, o: { get v() { return 1; }, m(x) { return x; } } };\n")):
            (self.root / name).write_text(text)
            self.assertTrue(es_slowdown.slow_tree(self.root, [name]))
            run = subprocess.run([NODE, "--check", name], cwd=self.root, capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
        run = subprocess.run([NODE, "-e", "const m = require('./script.cjs'); console.log(m.a(), new m.K().a, m.pick(1)(1), m.o.v, m.o.m(5))"],
                             cwd=self.root, capture_output=True, text=True, timeout=60)
        self.assertEqual((run.returncode, run.stdout.strip()), (0, "1 1 2 1 5"), run.stderr)

    def test_without_the_rule_for_names_declared_twice_the_file_would_not_parse(self):
        # What the rule keeps a slowdown from: a block that declares a function and a var of one name.
        text = "function dup() { var inner = 1; function inner() {} return inner; }\nmodule.exports = dup;\n"
        (self.root / "dup.cjs").write_text(text)
        with patch.object(es_slowdown, "_redeclared", return_value=False):
            self.assertEqual(es_slowdown.slow_tree(self.root, ["dup.cjs"]), 1)
        run = subprocess.run([NODE, "--check", "dup.cjs"], cwd=self.root, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("has already been declared", run.stderr)


STRICT = '''type Kind = "a" | "b";
type Result = { ok: true; value: number } | { ok: false };
export const pick = (kind: Kind): Result => {
  switch (kind) {
    case "a":
      return { ok: true, value: 1 };
    case "b":
      return { ok: false };
  }
};
export function chosen(kind: Kind): number {
  switch (kind) {
    case "a": return 1;
    case "b": return 2;
  }
}
export const isString = (x: unknown) => typeof x === "string";
export const strings = (xs: unknown[]): string[] => xs.filter(isString);
export class Base { constructor(readonly a: number) {} }
export class Shape extends Base {
  private count = 0;
  readonly name: string;
  handler = (e: number) => { this.go(e); };
  constructor(private readonly side: number) { super(side); this.name = "s"; }
  get area(): number { return this.side ** 2; }
  set area(v: number) { this.count = v; }
  go(e: number) { return e + this.count; }
  static of(n: number): number { if (n > 1) { return 1; } throw new Error("x"); }
}
export function assertNumber(x: unknown): asserts x is number { if (typeof x !== "number") { throw new Error("no"); } }
export function never(): never { throw new Error("never"); }
'''
OPTIONS = {"strict": True, "noImplicitReturns": True, "noUnusedLocals": True, "noUnusedParameters": True,
           "allowUnreachableCode": False, "noFallthroughCasesInSwitch": True, "exactOptionalPropertyTypes": True,
           "noUncheckedIndexedAccess": True, "target": "ES2022", "module": "ESNext", "moduleResolution": "Bundler",
           "noEmit": True, "types": [], "lib": ["ES2022"], "skipLibCheck": True}


@unittest.skipUnless(NODE and TSC is not None and TSC.is_file(),
                     "needs node and a TypeScript compiler (NANOLIZE_TEST_NODE_MODULES names a node_modules that holds typescript)")
class CompilerTests(unittest.TestCase):
    def test_a_strict_compiler_accepts_a_slowed_file_as_it_accepted_the_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tsconfig.json").write_text(json.dumps({"compilerOptions": OPTIONS, "files": ["sample.ts"]}))

            def said(text):
                (root / "sample.ts").write_text(text)
                run = subprocess.run([NODE, str(TSC), "-p", "tsconfig.json", "--pretty", "false"], cwd=root, capture_output=True,
                                     text=True, timeout=300)
                return run.returncode, run.stdout
            self.assertEqual(said(STRICT), (0, ""))
            found = es_slowdown.slow(STRICT, "sample.ts")
            self.assertEqual((found["bodies"], found["unslowed"]), (12, []))
            self.assertEqual(said(found["text"]), (0, ""))
            # With a condition around the call of the finally, the compiler says that the functions which end
            # in a switch over every case lack a return, or that the finally is not reached.
            code, printed = said(found["text"].replace(" finally { " + marks("sample.ts")[1] + "; }",
                                                       " finally { if (__nanolize_started >= 0) { " + marks("sample.ts")[1] + "; } }"))
            self.assertNotEqual(code, 0)
            self.assertRegex(printed, r"error TS(2366|7027)")


if __name__ == "__main__":
    unittest.main()
