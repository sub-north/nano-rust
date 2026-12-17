# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The rules a designed vitest file obeys before it runs, and the scope audit of a test file of an ES-module project."""
import ast
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from nanolize import check_scope, design_static, design_static_es, ecosystems, es_modules, leaf_test_design

GOOD = """import { describe, expect, it, test } from "vitest";
import { add, type Sum } from "../../src/math.js";

describe("math", () => {
  test("adds", () => { expect(add(1, 2)).toBe(3); });
  describe("edges", () => {
    it("rejects text", () => { expect(() => add("a", 1)).toThrow(TypeError); });
  });
  test.each([[1, 1, 2], [2, 2, 4]])("adds %i and %i", (a, b, sum) => { expect(add(a, b)).toBe(sum); });
  test.skip("is not run", () => { expect(1).toBe(2); });
  test.todo("is not written");
});
"""


# What the program for a designer's drafts says last of a benchmark file it read: what it does not check of one.
UNCHECKED = ("    (not checked here, of a benchmark file: that it exports a bench_ function and how many it may hold, the form "
             "of its bench_ and setup_ functions, the comment above each bench_ function, the claim each measures where the "
             "payload gives claims, and that it defines no test and takes nothing else from the test runner)")


def reasons(text, **more):
    return design_static_es.static_reasons(text, **more)


class StaticRuleTests(unittest.TestCase):
    def test_a_file_that_obeys_the_rules_is_refused_for_nothing(self):
        self.assertEqual(reasons(GOOD), [])
        self.assertEqual(design_static_es.test_names(GOOD),
                         ["math > adds", "math > edges > rejects text", "math > adds %i and %i"])

    def test_a_text_that_does_not_close_does_not_parse(self):
        self.assertEqual(reasons(GOOD + "const open = `never closed ${"), ["does_not_parse", "unterminated (line 13)"])
        self.assertEqual(reasons(GOOD.replace("});\n", "", 1))[0], "does_not_parse")
        self.assertIsNone(design_static_es.test_names(GOOD + "const open = 'never closed"))

    def test_a_file_needs_a_test_that_runs_and_an_assertion(self):
        self.assertEqual(reasons('import { expect } from "vitest";\nexpect(1).toBe(1);\n'), ["no_test_function"])
        self.assertEqual(reasons('import { test } from "vitest";\ntest("nothing", () => { run(); });\n'), ["no_assertion"])
        only_skipped = 'import { expect, test } from "vitest";\ntest.skip("off", () => { expect(1).toBe(1); });\n' \
                       'test.todo("later");\n'
        self.assertEqual(reasons(only_skipped), ["no_test_function"])
        # What a string or a comment says is no test and no assertion.
        self.assertEqual(reasons('const text = "test(\'a\', () => { expect(1) })"; // it("b", () => expect(2))\n'),
                         ["no_assertion", "no_test_function"])
        self.assertEqual(reasons('import assert from "node:assert";\nit("uses assert", () => { assert.equal(1, 1); });\n'), [])
        # A test with type arguments is a test: the reader does not list such a call, and a file whose only
        # tests were written that way was refused as one without a test.
        typed = 'import { expect, test } from "vitest";\ntest%s<[number]>([[1]])("holds %%i", (n) => { expect(n).toBe(1); });\n'
        self.assertEqual(reasons(typed % ".each"), [])
        self.assertEqual(reasons(typed % ".skip.each"), ["no_test_function"])
        self.assertEqual(reasons('describe.skip("off", () => {\n%s});\n' % (typed % ".each")), ["no_test_function"])
        # A function or a method declared with type parameters under the name of a test is none, as one declared
        # without them is none: only a call counts.
        for declared in ("function it<T>(x: T) { expect(x).toBe(x); }", "export function test<T>(x: T): T { expect(x).toBe(x); "
                         "return x; }", "class Own { it<T>(x: T) { expect(x).toBe(x); } }",
                         "class Own { test<T>(x: T): void { expect(x).toBe(x); } }", "function it(x) { expect(x).toBe(x); }"):
            with self.subTest(declared=declared):
                self.assertEqual(reasons('import { expect } from "vitest";\n' + declared + "\n"), ["no_test_function"])
        self.assertEqual(reasons('import { expect, test } from "vitest";\ntest<[number]>("holds", () => { expect(1).toBe(1); });\n'), [])

    def test_what_reaches_the_network_another_process_or_the_runtime_is_no_import(self):
        for specifier in ("node:child_process", "child_process", "http", "node:https", "net", "node:dns/promises",
                          "worker_threads", "node:vm", "node:module", "axios", "undici/types", "sinon", "execa"):
            with self.subTest(specifier=specifier):
                text = GOOD + 'import other from "%s";\n' % specifier
                self.assertEqual(reasons(text), ["forbidden_import", "imports: " + specifier])
                self.assertEqual(reasons(GOOD + 'const other = require("%s");\n' % specifier),
                                 ["forbidden_import", "imports: " + specifier])
        for specifier in ("node:fs", "node:path", "vitest", "./http", "../../src/net/http.js", "@scope/http", "httpx"):
            with self.subTest(specifier=specifier):
                self.assertEqual(reasons(GOOD + 'import other from "%s";\n' % specifier), [])
        # The project's own package may be named like one; the built-in under its own prefix is never the project's.
        self.assertEqual(reasons(GOOD + 'import got from "got";\n', owned=frozenset({"got"})), [])
        self.assertEqual(reasons(GOOD + 'import http from "node:http";\n', owned=frozenset({"http"})),
                         ["forbidden_import", "imports: node:http"])

    def test_an_import_of_a_name_only_a_run_knows_is_refused(self):
        self.assertEqual(reasons(GOOD + "const loaded = await import(name);\n"),
                         ["forbidden_import", "imports: a name only a run knows (line 13)"])
        self.assertEqual(reasons(GOOD + "const loaded = require(`./${name}`);\n")[0], "forbidden_import")
        self.assertEqual(reasons(GOOD + 'const loaded = await import("../../src/lazy.js");\n'), [])

    def test_what_replaces_a_part_of_the_project_or_runs_text_is_no_call(self):
        for call, named in (('vi.mock("../../src/math.js")', "vi.mock"), ('vi.doMock("../../src/math.js")', "vi.doMock"),
                            ("vi.spyOn(console, 'log')", "vi.spyOn"), ('vi.stubGlobal("fetch", fake)', "vi.stubGlobal"),
                            ('jest.mock("x")', "jest.mock"), ('Object.defineProperty(target, "a", {})', "Object.defineProperty"),
                            ("Object.setPrototypeOf(a, b)", "Object.setPrototypeOf"), ('Reflect.set(a, "b", 1)', "Reflect.set"),
                            ('eval("1")', "eval"), ('new Function("return 1")', "Function"), ("fetch(url)", "fetch"),
                            ("globalThis.fetch(url)", "globalThis.fetch"), ("new WebSocket(url)", "WebSocket"),
                            ('process.binding("fs")', "process.binding"), ("anything.at.all.spyOn(a)", "anything.at.all.spyOn"),
                            ("`${ eval(text) }`", "eval")):
            with self.subTest(call=call):
                self.assertEqual(reasons(GOOD + "const made = " + call + ";\n"), ["forbidden_call", "calls: " + named])
        for call in ("client.fetch(url)", "pattern.exec(text)", "vi.fn()", "Object.assign({}, a)", "made.mock.calls",
                     "Reflect.get(a, 'b')", "evaluate(text)"):
            with self.subTest(call=call):
                self.assertEqual(reasons(GOOD + "const made = " + call + ";\n"), [])

    def test_a_forbidden_thing_reached_in_a_way_that_is_no_call_by_its_name_is_refused(self):
        # Before: each of these lines passed, and did what the rule above it forbids.
        for line, named in (
                # a member that loads what an import may not, and Function without its name
                ('process.getBuiltinModule("child_process").execSync("ls");', "process.getBuiltinModule"),
                ('process.mainModule.require("child_process");', "process.mainModule.require"),
                ('(() => 0).constructor.constructor("code")();', ".constructor.constructor"),
                ('made.constructor("code");', "made.constructor"),
                # a computed member of a guarded object, and of anything where the name is written out
                ('globalThis["fe" + "tch"](url);', "globalThis[...]"), ("self[name](1);", "self[...]"),
                ('vi["mock"]("x");', 'vi[...], ["mock"]'), ('vi?.["mock"]("x");', 'vi[...], ["mock"]'),
                ('process["dlopen"](a, b);', 'process[...], ["dlopen"]'), ('Reflect["set"](a, "b", 1);', "Reflect[...]"),
                ('globalThis.process["binding"]("fs");', 'globalThis.process[...], ["binding"]'),
                ('made["constructor"]("code");', '["constructor"]'),
                ('`${ vi["mock"]("x") }`;', 'vi[...], ["mock"]'),
                # an indirect call
                ('(0, eval)("1");', "eval (as a value)"), ('Reflect.apply(eval, null, ["1"]);', "eval (as a value)"),
                ('setTimeout(eval, 0, "1");', "eval (as a value)"), ("String(eval);", "eval (as a value)"),
                ('Function.apply(null, ["return 1"]);', "Function.apply"), ('eval.bind(null)("1");', "eval.bind"),
                ("[fetch][0](url);", "fetch (as a value)"), ("new Function;", "Function (as a value)"),
                ("globalThis.window.fetch(url);", "globalThis.window.fetch"),
                # a guarded object or a forbidden member taken as a value
                ("const { stubGlobal: stub } = vi; stub('a', 1);", "vi (as a value)"),
                ("const other = vi; other.fn();", "vi (as a value)"), ("const run = cond ? vi : made;", "vi (as a value)"),
                ('const double = vi.mock; double("x");', "vi.mock"), ('const set = Reflect.set; set(a, "b", 1);', "Reflect.set"),
                ("const get = fetch; get(url);", "fetch (as a value)"), ("globalThis.fetch = made;", "globalThis.fetch (as a value)"),
                ('const { defineProperty: define } = Object; define(a, "b", {});', "Object (as a value)"),
                ('const load = require; load("x");', "require (as a value)"), ("export { vi };", "vi (as a value)"),
                ("expect.any(vi);", "vi (as a value)"), ('expect.any(Function).sample("code");', "Function (as a value)"),
                # a call with type arguments
                ('vi.spyOn<Thing, "run">(made, "run");', "vi.spyOn"), ('vi.mock<Module>("../../src/math.js");', "vi.mock"),
                ("fetch<Reply>(url);", "fetch")):
            with self.subTest(line=line):
                self.assertEqual(reasons(GOOD + line + "\n"), ["forbidden_call", "calls: " + named])
        # A name an import gives to one of them is that one, as for a pytest file.
        for line, named in (('import { vi as other } from "vitest"; other["mock"]("x");', 'other[...], ["mock"]'),
                            ('import * as all from "vitest"; all.vi["mock"]("x");', 'all.vi[...], ["mock"]'),
                            ('import * as all from "vitest"; const { vi: other } = all;', "all (as a value)"),
                            ('import own from "node:process"; own["dlopen"](a, b);', 'own[...], ["dlopen"]'),
                            ('import { spyOn as watch } from "tinyspy"; watch(made, "run");', "watch")):
            with self.subTest(line=line):
                self.assertEqual(reasons(GOOD + line + "\n"), ["forbidden_call", "calls: " + named])

    def test_what_may_not_be_called_is_not_called_through_call_apply_or_bind_either(self):
        # Before: require.call(null, "child_process") passed, and under vitest it ran a command: the indirect
        # members were refused after a forbidden global alone, and require is a guarded object.
        for line, named in (("const out = require.call(null, 'child_process').execSync('echo done');", "require.call"),
                            ("require.apply(null, ['child_process']);", "require.apply"),
                            ("require.bind(null)('child_process');", "require.bind"),
                            ("Reflect.apply(require, null, ['child_process']);", "require (as a value)"),
                            ("Function.prototype.call.call(require, null, 'child_process');", "require (as a value)"),
                            ("Object.call(null);", "Object.call"), ("import.meta.glob.call(null, '../src/*.ts');", "import.meta.glob.call"),
                            # a member that may not be called, on anything
                            ("module.require.call(module, 'child_process');", "module.require.call"),
                            ("made.constructor.call(null, 'code');", "made.constructor.call"),
                            ("made.constructor.bind(null)('code');", "made.constructor.bind"),
                            ("thing.spyOn.apply(thing, [made, 'run']);", "thing.spyOn.apply")):
            with self.subTest(line=line):
                self.assertEqual(reasons(GOOD + line + "\n"), ["forbidden_call", "calls: " + named])
        for line in ("Reflect.apply(add, null, [1, 2]);", "made.call(null, 1);", "add.bind(null, 1)(2);",
                     "add.apply(null, [1, 2]);", "require.resolve('lodash');"):
            with self.subTest(line=line):
                self.assertEqual(reasons(GOOD + line + "\n"), [])

    def test_a_loading_call_of_vitest_is_an_import_only_where_it_is_called_plainly(self):
        # Before: each of these loaded node:child_process and no rule read the module's name, nor did the
        # contract gate read the file of the project such a call takes whole.
        for line, named in (("const cp = await vi.importActual?.('node:child_process');", "vi.importActual?.()"),
                            ("const cp = await (vi.importActual)('node:child_process');", "vi.importActual (as a value)"),
                            ("const cp = await (0, vi.importActual)('node:child_process');", "vi.importActual (as a value)"),
                            ("const cp = await vi.importActual.call(null, 'node:child_process');", "vi.importActual.call"),
                            ("const load = vi.importActual; await load('node:child_process');", "vi.importActual (as a value)"),
                            ("await vi.importMock.bind(null)('../../src/math.js');", "vi.importMock.bind"),
                            ("await jest.requireActual?.('http');", "jest.requireActual?.()"),
                            ("await thing.importActual?.('http');", "thing.importActual?.()"),
                            ('await made["importActual"]("http");', '["importActual"]')):
            with self.subTest(line=line):
                self.assertEqual(reasons(GOOD + line + "\n"), ["forbidden_call", "calls: " + named])
        # The plain call is an import: of a forbidden module it is one, of another it is refused for nothing.
        self.assertEqual(reasons(GOOD + "await vi?.importActual('node:child_process');\n"),
                         ["forbidden_import", "imports: node:child_process"])
        for line in ("await vi.importActual('lodash');", "await vi?.importActual('lodash');",
                     "const real = await vi.importActual<typeof import('lodash')>('lodash');"):
            with self.subTest(line=line):
                self.assertEqual(reasons(GOOD + line + "\n"), [])

    def test_a_name_in_a_type_is_no_value(self):
        # Before: a type was refused under the words "as a value", and so was a constructor a matcher of
        # an expectation compares with.
        for line in ("expectTypeOf(add).toEqualTypeOf<Function>();", "expectTypeOf<Function>().toBeFunction();",
                     "type Call = Function;", "export type Global = typeof fetch;", "type Pair = [Function, Object];",
                     "type Later\n  = Function;",
                     "type Bag = { run: Function; self?: Object };", "const call = add as unknown as Function;",
                     "const bag = made as Record<string, Function>;", "const kept = made satisfies Object;",
                     "const world = made as typeof globalThis;", "let later: Function;", "let mock: typeof vi;",
                     "const list: Array<Function> = [];", "const take: (cb: Function) => void = run;",
                     "function take(cb: Function, other?: Object) { return 1; }",
                     "const pick = (cb: Function, ...rest: Object[]) => 1;",
                     "expect(made.constructor).toBe(Object);", "expect(made).not.toBe(Function);",
                     "expect(typeOf(made)).toEqual(Object);"):
            with self.subTest(line=line):
                self.assertEqual(reasons(GOOD + line + "\n"), [])
        # What only looks like one of those places is a value still.
        for line, named in (("const pick = made as other ? eval : made;", "eval"), ("const call: Function = eval;", "eval"),
                            ("let call: Function = Function;", "Function"), ("const call = <Function>eval;", "Function (as a value), eval (as a value)"),
                            ("const as = 1; const kept = as\nfetch.call(null, url);", "fetch.call"),
                            ("const kept = made\nas\nglobalThis.fetch = made;", "globalThis.fetch"),
                            # ``as`` and ``type`` are names a file may use for its own things
                            ("if (made) as(fetch);", "fetch"), ("if (made) run(); else as [fetch];", "fetch"),
                            ("type\nKept = eval;", "eval"), ("const list = [a < b.c(), eval, d > (c)];", "eval"),
                            ("const odd = a < fetch > made;", "fetch"), ("const bag = { a: 1, b: fetch };", "fetch"),
                            ("const list = [a < 1 + 1, eval, d > (c)];", "eval"), ("const pick = cond ? (made) : eval;", "eval"),
                            ("run(a, cond ? b : fetch);", "fetch"), ("const bag = { a: eval };", "eval"),
                            ("const either = (made as any) || fetch;", "fetch"),
                            ("const pick = (cb: Function = fetch) => 1;", "fetch"),
                            # a constructor is compared with by a matcher of an expectation, and by nothing else
                            ("expect(isObject(Object)).toBe(false);", "Object"), ("[1, 2].map(Object);", "Object"),
                            ("made.toBe(Object);", "Object"), ("expect(made).toBe(Object).sample;", "Object"),
                            ("expect(made).toBe(globalThis);", "globalThis"), ("for (const key in globalThis) { run(key); }", "globalThis")):
            with self.subTest(line=line):
                named = named if "(as a value)" in named or named == "fetch.call" else named + " (as a value)"
                self.assertEqual(reasons(GOOD + line + "\n"), ["forbidden_call", "calls: " + named])
        # Type arguments are read as the compiler reads them, in a file that is TypeScript's: there
        # ``a < b, eval, d > (c)`` is a call of a with three types, and in a JavaScript file three values.
        line = "const list = [a < b, eval, d > (c)];\n"
        self.assertEqual(reasons(GOOD + line), [])
        self.assertEqual(reasons(GOOD + line, path="designed.test.mjs"), ["forbidden_call", "calls: eval (as a value)"])
        self.assertEqual(reasons(GOOD + "let later = made as Function;\n", path="designed.test.js"),
                         ["forbidden_call", "calls: Function (as a value)"])

    def test_what_only_names_such_an_object_or_reads_a_member_of_it_is_refused_for_nothing(self):
        for line in ("expect(spy).toHaveBeenCalledWith(expect.any(Function));", "expect(made).toBeInstanceOf(Function);",
                     "assert.instanceOf(made, Function);", "expect(made).toEqual(expect.any(Object));",
                     'if (typeof window !== "undefined") { run(); }', "const is = made instanceof Object;", "typeof fetch;",
                     "process.env.NODE_ENV;", "process.cwd();", "vi.useFakeTimers(); afterEach(vi.useRealTimers);",
                     "Object.keys(made).length;", "Object(made);", "const client = { fetch(url) { return 1; } };",
                     'make({ fetch: fake, window: 3, process: "x" });', "class Fake { fetch() {} constructor(a) { this.a = a; } }",
                     "pipeline.process(data);", "event.window[0];", "thing.self.name;", 'require("node:fs");',
                     'require.resolve("../../src/math.js");', "made.constructor.name;", "expect(made.constructor).toBe(Thing);",
                     "WebSocket.OPEN;", 'const list = ["mock", "require", "constructor"];', 'call(["constructor"]);',
                     "vi.fn<() => number>();", "expect<number>(add(1, 2)).toBe(3);", "if (a < b && c > (d)) { run(); }",
                     "const sum = add<number>(1, 2);", "globalThis.structuredClone(made);", "window.location.href;",
                     "type Row = { window?: number; process: string };", "function view(window: number) { return 1; }",
                     'new URL("./a.json", import.meta.url);', "vi.mocked(add);"):
            with self.subTest(line=line):
                self.assertEqual(reasons(GOOD + line + "\n"), [])

    def test_a_module_that_vitest_loads_or_a_url_names_is_an_import(self):
        # Before: vi.importActual("child_process") gave the module that no import may name.
        for line, named in (('await vi.importActual("node:child_process");', "node:child_process"),
                            ('await vi.importActual<any>("child_process");', "child_process"),
                            ('await vi.importMock("undici");', "undici"), ('jest.requireActual("http");', "http"),
                            ("await vi.importActual(name);", "a name only a run knows (line 13)"),
                            ('await import("data:text/javascript,export default 1");', "data:text/javascript,export default 1"),
                            ('await import("https://example.test/x.js");', "https://example.test/x.js"),
                            ('import other from "file:///tmp/x.js";', "file:///tmp/x.js")):
            with self.subTest(line=line):
                self.assertEqual(reasons(GOOD + line + "\n"), ["forbidden_import", "imports: " + named])
        for line in ('await vi.importActual("lodash");', 'await vi.importActual("../../src/math.js");',
                     'import fs from "node:fs";'):
            with self.subTest(line=line):
                self.assertEqual(reasons(GOOD + line + "\n"), [])

    def test_a_test_that_is_not_sure_to_run_or_that_inverts_is_no_test(self):
        # Before: a file whose only tests were these passed as one with a test that runs.
        head = 'import { describe, expect, it, test } from "vitest";\n'
        body = '() => { expect(1).toBe(1); }'
        for only in ('describe.skip("s", () => { test("a", %s); });', 'describe.todo("s", () => { it("a", %s); });',
                     'describe.skip(name, () => { describe("inner", () => { test("a", %s); }); });',
                     'describe.skipIf(cond)("s", () => { test("a", %s); });', 'describe.runIf(cond)("s", () => { test("a", %s); });',
                     'test.skipIf(true)("a", %s);', 'test.runIf(cond)("a", %s);', 'test.fails("a", %s);', 'it.fails("a", %s);',
                     'test.concurrent.skip("a", %s);', 'it.skip.each([1])("a %%i", %s);', 'test.skip("a", %s); test.todo("b");'):
            with self.subTest(only=only):
                self.assertEqual(reasons(head + only % body + "\n"), ["no_test_function"])
                # Beside a test that runs such a one refuses nothing.
                self.assertEqual(reasons(head + only % body + '\ntest("runs", %s);\n' % body), [])
        for runs in ('describe("s", () => { test("a", %s); });', 'test.each([1])("a %%i", %s);', 'it.concurrent("a", %s);',
                     'describe.each([1])("s %%i", () => { test("a", %s); });', 'test.only("a", %s);'):
            with self.subTest(runs=runs):
                self.assertEqual(reasons(head + runs % body + "\n"), [])
        # The cases of a file are those its report names: none of a suite that does not run, and one that
        # runs by a condition or expects a failure is a case all the same.
        text = head + ('describe.skip("off", () => { test("a", %s); });\ndescribe("on", () => { test.fails("b", %s); });\n'
                       'test.skipIf(cond)("c", %s);\ntest.runIf(cond)("d", %s);\ntest.skip("e", %s);\n' % ((body,) * 5))
        self.assertEqual(design_static_es.test_names(text), ["on > b", "c", "d"])

    def test_a_name_that_starts_with_an_underscore_is_private(self):
        for line, named in (("const value = thing._hidden;", "_hidden"), ("const _local = 1;", "_local"),
                            ('import { _inner } from "../../src/math.js";', "_inner"),
                            ('import inner from "../../src/_private/math.js";', "../../src/_private/math.js"),
                            ("const made = { _id: 1 };", "_id"), ("thing.__proto__ = null;", "__proto__")):
            with self.subTest(line=line):
                self.assertEqual(reasons(GOOD + line + "\n"), ["private_name", "names: " + named])
        for line in ("for (const _ of [1, 2]) { count(); }", "const here = __dirname + __filename;",
                     'const made = { "_id": 1 };', "const text = 'thing._hidden';", "// thing._hidden",
                     'import fixture from "./__fixtures__/a.js";'):
            with self.subTest(line=line):
                self.assertEqual(reasons(GOOD + line + "\n"), [])
        # An export an import takes by a string is the name it is, and the name it is given is one too. (Read as
        # a string it was no name at all, so any private export passed the gate in that form.)
        self.assertEqual(reasons(GOOD + 'import { "_inner" as inner } from "../../src/math.js";\n'),
                         ["private_name", "names: _inner"])
        self.assertEqual(reasons(GOOD + 'import { inner as _mine } from "../../src/math.js";\n'), ["private_name", "names: _mine"])
        self.assertEqual(reasons(GOOD + 'import { "inner-most" as inner } from "../../src/math.js";\n'), [])
        # The names come in the order of the file, an import's with its statement.
        self.assertEqual(reasons("thing._first;\n" + GOOD + 'import { "_inner" as inner, _other } from "../../src/math.js";\n'
                                 "thing._last;\n"), ["private_name", "names: _first, _inner, _other, _last"])

    def test_an_export_the_contract_fixes_is_no_private_name(self):
        # The contract fixes exports that start with an underscore and files below a directory so named, and a
        # reviewer is told that what it fixes is public. The gate knew nothing of the list and refused every
        # form a designer was told of.
        files = {"src/state.ts": {}, "src/_internal/helper.ts": {}, "src/_internal/other.ts": {}, "src/legacy.js": {},
                 "src/legacy.d.ts": {}}
        listed = ["src/state.ts:_reset", "src/state.ts:add", "src/_internal/helper.ts:helper", "src/legacy.js:_old"]
        path = "tests/nanolize_contracts/state/a.test.ts"
        head = 'import { expect, test } from "vitest";\n'
        body = 'test("a", () => { expect(%s).toBe(1); });\n'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "package.json").write_text(json.dumps({"name": "mylib", "imports": {"#state": "./src/state.ts"}}))

            def gate(lines, used, names=listed, tree=root):
                return design_static_es.static_reasons(head + lines + "\n" + body % used, frozenset(), path, names, files, tree)

            for lines, used in (
                    ('import { _reset } from "../../../src/state";', "_reset()"),
                    ('import { _reset as reset } from "../../../src/state";', "reset()"),
                    ('import { "_reset" as reset } from "../../../src/state";', "reset()"),
                    ('import { _reset, add } from "../../../src/state";', "add(_reset)"),
                    ('import { _reset } from "../../../src/state";', "({ reset: _reset }).reset()"),  # the value of a key
                    ('import { _reset } from "../../../src/state";\nconst run = () => { _reset(); return 1; };', "run()"),
                    ('import { _reset } from "#state";', "_reset()"),  # a name the project's own files place
                    ('import { helper } from "../../../src/_internal/helper";', "helper()"),  # the path of a listed file
                    # The contract names the JavaScript file that a declaration file beside it declares.
                    ('import { _old } from "../../../src/legacy.js";', "_old()")):
                with self.subTest(lines=lines, used=used):
                    self.assertEqual(gate(lines, used), [])
                    self.assertEqual(gate(lines, used, None)[0], "private_name")  # a job without a contract: as before
            for lines, used, named in (
                    # An export the list does not hold, in either form, and a file it names no export of.
                    ('import { _secret } from "../../../src/state";', "_secret()", "_secret"),
                    ('import { "_secret" as secret } from "../../../src/state";', "secret()", "_secret"),
                    ('import { thing } from "../../../src/_internal/other";', "thing()", "../../../src/_internal/other"),
                    ('import type { Shape } from "../../../src/_internal/other";', "1", "../../../src/_internal/other"),
                    # The same export of another file, and of a package.
                    ('import { _reset } from "../../../src/_internal/helper";', "_reset()", "_reset"),
                    ('import { _reset } from "lodash";', "_reset()", "_reset"),
                    # The contract fixes exports and never a member: a member and a key are private whatever
                    # they are named like, and so is another name the file gives the export.
                    ('import { _reset, add } from "../../../src/state";', "add._reset", "_reset"),
                    ('import { _reset } from "../../../src/state";', "({ _reset: 1 }).size", "_reset"),
                    ('import { add as _add } from "../../../src/state";', "_add()", "_add"),
                    # The import's name passes where it is read by itself, and nowhere else: a shorthand between
                    # braces takes, in a pattern, the member of that name out of another value, and a name the
                    # file declares again is the file's own. (The first three passed, and read ``add._reset``.)
                    ('import { _reset, add } from "../../../src/state";\nconst { _reset: other } = add as any;', "other", "_reset"),
                    ('import { _reset, add } from "../../../src/state";', "(({ _reset }) => _reset)(add)", "_reset"),
                    ('import { _reset, add } from "../../../src/state";\nconst take = () => { const { _reset } = add as any; '
                     'return _reset; };', "take()", "_reset"),
                    ('import { _reset } from "../../../src/state";', "({ _reset }).size", "_reset"),
                    ('import { _reset } from "../../../src/state";\nclass Own { _reset = 1; }', "new Own()", "_reset"),
                    ('import { _reset } from "../../../src/state";\nconst make = () => { const _reset = 1; return _reset; };',
                     "make()", "_reset"),
                    ('import * as _state from "../../../src/state";', "1", "_state")):
                with self.subTest(lines=lines, used=used):
                    self.assertEqual(gate(lines, used), ["private_name", "names: " + named])
            # The export a listed import takes is held to the list by the contract gate as before, and one that this
            # gate lets pass is never one the contract gate refuses.
            for lines in ('import { _reset } from "../../../src/state";', 'import { "_reset" as reset } from "../../../src/state";',
                          'import { helper } from "../../../src/_internal/helper";', 'import { _reset } from "#state";'):
                test = {"path": path, "content": head + lines + "\n" + body % "1"}
                self.assertEqual(leaf_test_design._es_contract_reasons(test, files, listed, root), [])
            # Without the tree a name that is no path leads nowhere, and what it imports stays private.
            self.assertEqual(gate('import { _reset } from "#state";', "_reset()", tree=None), ["private_name", "names: _reset"])
            self.assertEqual(gate('import { _reset } from "../../../src/state";', "_reset()", tree=None), [])
            # The design's gate gives the list, the plan's files and its tree to these rules.
            test = {"path": path, "content": head + 'import { _reset } from "#state";\n' + body % "_reset()"}
            for names, private in ((listed, []), (None, ["private_name", "names: _reset"])):
                self.assertEqual(leaf_test_design._proposal_reasons(test, "state", root, set(), kind=ecosystems.NODE,
                                                                    listed=names, files=files), private)

    def test_the_designer_of_vitest_files_reads_what_these_rules_hold(self):
        plain = leaf_test_design._designer_prompt(60, kind=ecosystems.NODE)
        graph = leaf_test_design._designer_prompt(60, graph=True, kind=ecosystems.NODE)
        for told in (plain, graph):  # with or without a contract: an export an import takes is a name under the rule
            self.assertIn("an export an import or a require takes (also where it takes it by a string, which is refused "
                          "whatever it names where it holds a backslash, or gives it another name) or a part of a path that "
                          "is imported or required", told)
            self.assertIn("it needs Python 3.8 or later on this machine and nothing else, and where there is none, or the "
                          "program is not in this workspace, read each file against these rules instead.", told)
        # What the designer's own entry says of a whole module does not contradict the shared entry below it.
        self.assertIn("of a project file other than one the list writes path:=, of which more below)", graph)
        self.assertEqual(graph.count("default stands for a default export"), 1)
        self.assertIn("and so is that name where the file declares it again (const _name = require(path)._name) or writes "
                      "it alone between braces anywhere else ({ _name })", graph)

    def test_what_follows_the_specifier_of_an_import_is_read_like_the_rest_of_the_file(self):
        # The names an import statement takes and binds are read from the file's record, so the rules pass over
        # them in the text. They passed over the whole statement as the reader ends it, and the reader takes a
        # block after ``assert`` for a part of the import, also on the next line, where the runtime reads a
        # statement and a block that it executes: a private member in such a block was read by no rule.
        head = 'import { assert, expect, test, vi } from "vitest";\nimport { add } from "../../../src/state"\nassert\n'
        block = '{\n  test("a", () => { expect(%s).toBe(1); });\n}\n'
        files, listed = {"src/state.ts": {}}, ["src/state.ts:add"]
        path = "tests/nanolize_contracts/state/a.test.ts"
        for names in (None, listed):
            with self.subTest(names=names):
                gate = lambda text: design_static_es.static_reasons(text, frozenset(), path, names, files)  # noqa: E731
                self.assertEqual(gate(head + block % "add._hidden.value"), ["private_name", "names: _hidden"])
                self.assertEqual(gate(head + block % "(vi as any)"), ["forbidden_call", "calls: vi (as a value)"])
                self.assertEqual(gate(head + block % "add(0, 1)"), [])
                # The attributes of an import hold no name the rules mean, on its line or on the next.
                for attributes in (' with { type: "json" };', '\n  with { type: "json" };', ' assert { type: "json" };'):
                    self.assertEqual(gate('import { expect, test } from "vitest";\nimport data from "../../../src/state"'
                                          + attributes + '\ntest("a", () => { expect(data).toBe(1); });\n'), [])

    def test_the_codes_come_in_python_s_order_each_with_its_names(self):
        text = 'import http from "node:http";\nvi.mock("./a");\nconst a = b._c;\n'
        self.assertEqual(reasons(text), ["forbidden_call", "calls: vi.mock", "forbidden_import", "imports: node:http",
                                         "no_assertion", "no_test_function", "private_name", "names: _c"])
        many = "".join("thing._name%d;\n" % number for number in range(9))
        self.assertEqual(reasons(GOOD + many), ["private_name", "names: _name0, _name1, _name2, _name3, _name4"])

    def test_which_file_is_one_of_an_es_module_project(self):
        self.assertEqual([design_static_es.is_es(path) for path in ("a.test.ts", "A.TSX", "b.mjs", "test_a.py", "a.json")],
                         [True, True, True, False, False])


class ReaderListTests(unittest.TestCase):
    def test_the_calls_of_a_file(self):
        text = "\n".join([
            "describe('suite', () => { test('one', () => { expect(run(1)).toBe(2); }); });",
            "it.each([1])('each %s', (n) => {});",
            "test.each`a`('tagged', () => {});",
            "new Thing(1); obj.method(a)(b); const text = `${ inner('x') }`;",
            "class Kept { run(a) { return this.go(a); } }",
            "function declared(a) { if (a) { return (a)(1); } }",
        ])
        found = [(call["name"], call["first"], call["new"]) for call in es_modules.calls(text, "a.test.ts")]
        self.assertEqual(found, [
            ("describe", "suite", False), ("test", "one", False), ("expect", None, False), ("run", None, False),
            (".toBe", None, False), ("it.each", None, False), ("it.each()", "each %s", False),
            ("test.each", "tagged", False), ("Thing", None, True), ("obj.method", None, False),
            ("obj.method()", None, False), ("inner", "x", False), ("this.go", None, False)])
        first = es_modules.calls(text, "a.test.ts")[0]
        self.assertEqual((first["line"], first["column"], text[first["start"]], text[first["end"] - 1]), (1, 0, "(", ")"))

    def test_the_names_of_a_file(self):
        self.assertEqual(es_modules.names("const _a = b._c; `${ _d }`; '_e'; // _f\n_a;", "a.ts"), ["const", "_a", "b", "_c", "_d"])


class ProgramWorkspace(unittest.TestCase):
    """A designer's workspace with the program in it and what a design leaves there for it: the three classes below."""

    FOLDER = "tests/nanolize_contracts/state/"
    HEAD = 'import { expect, test } from "vitest";\n'
    BODY = 'test("a", () => { expect(%s).toBe(1); });\n'

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        (self.workspace / self.FOLDER).mkdir(parents=True)
        (self.workspace / ".nanolize").mkdir()
        (self.workspace / design_static_es.SCRIPT).write_text(design_static_es.script())
        (self.workspace / design_static_es.READER).write_text(design_static_es.reader())
        self.tell(["src/_internal/other.ts", "src/state.ts"], ["src/state.ts:_reset", "src/state.ts:add"],
                  ecosystems.get(ecosystems.NODE).designed_test["pattern"])

    def tell(self, files, listed, pattern, *ending):
        """The workspace as a design leaves it: the contract's list, and the settings that name it and the files."""
        self.files, self.listed, self.pattern = files, listed, pattern
        (self.workspace / ".nanolize/external-names.txt").write_text("".join(name + "\n" for name in listed))
        (self.workspace / design_static_es.SETTINGS).write_text(design_static_es.settings(
            self.FOLDER, pattern, {"mylib"}, ".nanolize/external-names.txt", files, *ending))

    def write(self, name, lines, used="1"):
        (self.workspace / self.FOLDER / name).write_text(self.HEAD + lines + "\n" + self.BODY % used)
        return self.FOLDER + name

    def run_program(self, *paths, cwd=None, script=design_static_es.SCRIPT):
        done = subprocess.run([sys.executable, "-I", script, *paths], cwd=cwd or self.workspace, capture_output=True,
                              text=True, timeout=120)
        self.assertEqual(done.stderr, "")
        return done.returncode, done.stdout.splitlines()

    def rules(self, path, *root):
        """What the harness says of the workspace's file at ``path``, with the same list and files as the program."""
        return design_static_es.static_reasons((self.workspace / path).read_text(), {"mylib"}, path, self.listed,
                                               self.files, *root)

    def printed(self, path, reasons):
        """What the program prints of a file if it says what the harness says, ``reasons``: a code, then its names."""
        joined = []
        for item in reasons:
            if item.startswith(("imports: ", "calls: ", "names: ", "unbalanced", "unterminated")):
                joined[-1] += ": " + item
            else:
                joined.append(item)
        return [path + (": REFUSED before it would run" if reasons else ": passes the rules before a run")] + [
            "    " + line for line in joined]

    def harness(self, path, text, form=None):
        """What the harness refuses the benchmark file ``text`` at ``path`` for before it runs it, in a design
        whose test files have ``form`` (either runner's name where none is given), in a tree that holds no draft."""
        from nanolize import languages
        original = tempfile.TemporaryDirectory()
        self.addCleanup(original.cleanup)
        (Path(original.name) / "package.json").write_text(json.dumps({"name": "mylib"}))
        return leaf_test_design._performance_reasons(
            {"path": path, "content": text, "kind": "time", "language": languages.NODE}, "state", Path(original.name), set(),
            record={"language": languages.NODE, "form": form} if form else None)


class ProgramTests(ProgramWorkspace):
    """The rules as the program a designer of vitest files runs on its drafts, with an interpreter that sees no nanolize."""

    def test_the_program_needs_the_reader_and_the_standard_library_alone(self):
        self.assertEqual((design_static_es.SCRIPT, design_static_es.READER, design_static_es.SETTINGS),
                         (".nanolize/check_vitest.py", ".nanolize/es_modules.py", ".nanolize/check_vitest.json"))
        # The program is the module's own code under a head of its own: the module's head lists, for whoever
        # maintains the rules, what they do not see, and a session that is held to them is not handed that list.
        module, program = Path(design_static_es.__file__).read_text(), design_static_es.script()
        self.assertTrue(program.startswith(design_static_es.PROGRAM_HEAD))
        self.assertEqual([ast.dump(node) for node in ast.parse(program).body[1:]],
                         [ast.dump(node) for node in ast.parse(module).body[1:]])
        self.assertIn("So this gate does not see:", ast.get_docstring(ast.parse(module)))
        for words in ("does not see", "con\" + \"structor", "{ skip: true }"):
            self.assertNotIn(words, ast.get_docstring(ast.parse(program)))
        self.assertEqual(design_static_es.reader(), Path(es_modules.__file__).read_text())
        standard = {"ast", "bisect", "functools", "inspect", "io", "json", "os", "posixpath", "re", "sys"}
        for source in (design_static_es.script(), design_static_es.reader()):
            module = ast.parse(source, feature_version=(3, 8))  # whatever Python 3 the designer's machine has
            imported = {alias.name for node in ast.walk(module) if isinstance(node, ast.Import) for alias in node.names}
            self.assertLessEqual(imported - {"es_modules"}, standard)
            # Of nanolize: the two imports this module makes as a part of it, which the program goes without.
            self.assertEqual([(node.level, node.module, [alias.name for alias in node.names])
                              for node in ast.walk(module) if isinstance(node, ast.ImportFrom)],
                             [(1, None, ["es_imports", "es_modules"]),
                              (1, "design_static", ["MAX_CONTENT_BYTES", "MAX_NAME", "MAX_NAMED"])] if "SCRIPT" in source else [])
        # As the program, the bounds it writes out are the ones it takes from design_static as a module.
        done = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, '.nanolize'); import check_vitest as "
                               "c; print(c.MAX_CONTENT_BYTES, c.MAX_NAME, c.MAX_NAMED, c.es_imports)"],
                              cwd=self.workspace, capture_output=True, text=True, timeout=120)
        self.assertEqual((done.stdout.split(), done.stderr), (
            [str(design_static.MAX_CONTENT_BYTES), str(design_static.MAX_NAME), str(design_static.MAX_NAMED), "None"], ""))

    def test_the_program_says_of_a_draft_what_the_harness_would_refuse_it_for(self):
        drafts = {
            "good.test.ts": ('import { add } from "../../../src/state";', "add(0, 1)"),
            "listed.test.ts": ('import { _reset } from "../../../src/state";', "_reset()"),
            "member.test.ts": ('import { add } from "../../../src/state";', "add._calls"),
            "taken.test.ts": ('import { "_secret" as secret } from "../../../src/state";', "secret()"),
            "below.test.ts": ('import { thing } from "../../../src/_internal/other";', "thing()"),
            "mocked.test.ts": ('import { vi } from "vitest";\nimport http from "node:http";\nvi.mock("../../../src/state");', "1"),
            "typed.test.ts": ('test.each<[number]>([[1]])("holds %i", (n) => { expect(n).toBe(1); });', "1"),
            "empty.test.ts": ("const value = 1;", "1")}
        paths = [self.write(name, *draft) for name, draft in drafts.items()]
        (self.workspace / self.FOLDER / "empty.test.ts").write_text("const value = 1;\n")
        (self.workspace / self.FOLDER / "open.test.ts").write_text(self.HEAD + 'test("a", () => { expect(1).toBe(1);\n')
        code, lines = self.run_program(*paths, self.FOLDER + "open.test.ts")
        expected = []
        for path in paths + [self.FOLDER + "open.test.ts"]:
            expected += self.printed(path, self.rules(path))
        self.assertEqual((code, lines[:-1]), (1, expected))
        self.assertEqual([line for line in expected if line.startswith("    ")], [
            "    private_name: names: _calls", "    private_name: names: _secret",
            "    private_name: names: ../../../src/_internal/other",
            "    forbidden_call: calls: vi.mock", "    forbidden_import: imports: node:http",
            "    no_assertion", "    no_test_function", "    does_not_parse: unbalanced (line 2)"])
        self.assertIn("say nothing of what only a run shows", lines[-1])
        self.assertIn("nothing of which exports of the project an external contract lets a file import", lines[-1])
        # Nothing refused: the exit status says so; no file is a usage error; a path is read from the workspace
        # however it is written and wherever the program is run.
        self.assertEqual(self.run_program(paths[0], paths[1]),
                         (0, [paths[0] + ": passes the rules before a run", paths[1] + ": passes the rules before a run", lines[-1]]))
        self.assertEqual(self.run_program()[0], 2)
        for path in (str(self.workspace / paths[1]), "tests/../" + paths[1]):
            self.assertEqual(self.run_program(path)[0], 0, path)
        self.assertEqual(self.run_program("listed.test.ts", "member.test.ts", cwd=self.workspace / self.FOLDER,
                                          script="../../../" + design_static_es.SCRIPT)[1][:3],
                         ["listed.test.ts: passes the rules before a run", "member.test.ts: REFUSED before it would run",
                          "    private_name: names: _calls"])
        # A file that is none a designer may answer with: its name, its place, its size.
        (self.workspace / "tests/elsewhere.test.ts").write_text(self.HEAD + self.BODY % "1")
        for name in ("Good.test.ts", "good.spec.ts", "test_good.py"):
            (self.workspace / self.FOLDER / name).write_text(self.HEAD + self.BODY % "1")
        (self.workspace / self.FOLDER / "big.test.ts").write_text("//" + "x" * design_static.MAX_CONTENT_BYTES)
        code, lines = self.run_program("tests/elsewhere.test.ts", self.FOLDER + "Good.test.ts", self.FOLDER + "good.spec.ts",
                                       self.FOLDER + "test_good.py", self.FOLDER + "big.test.ts", self.FOLDER + "absent.test.ts")
        named = "    invalid_path: a designed file is named <name>.test.ts, with lowercase letters, digits and underscores " \
                "before .test.ts"
        self.assertEqual((code, [line for line in lines if line.startswith("    ")]), (1, [
            "    invalid_path: write the file directly in " + self.FOLDER, named, named, named,
            "    too_large: a file holds at most 65536 bytes", "    unreadable: FileNotFoundError"]))

    def test_the_program_holds_a_benchmark_file_of_its_leaf_to_the_rules_it_has_of_one(self):
        # A leaf that is asked for benchmark files of ES modules writes bench_<name>.timed.ts beside its tests,
        # and its designer is told to run the program on every file and to correct what it names. The harness
        # holds such a file to its place and to the rules a test file's imports, calls and names obey (it holds
        # no test and asserts nothing, so the two codes that ask for them do not apply), and the program, told
        # how a benchmark file of the leaf is named, says the same of it; a last line names what the harness
        # holds such a file to besides. (The program first said of a valid benchmark file that a designed file
        # is named <name>.test.ts; then it read no file so named, and was silent on one that the harness refuses
        # by the very rules the program holds.)
        from nanolize import es_bench
        state = 'import { add } from "../../../src/state";\n'
        good = state + "\n// Adds two numbers.\nexport function bench_add() { return add(1, 2); }\n"
        texts = {
            "bench_state.timed.ts": good,
            "bench_bad.timed.ts": 'import { execSync } from "child_process";\nimport { _hidden } from "../../../src/state";\n'
                                  + good.replace("add(1, 2)", "add._calls"),
            # An export the contract lists: a test file may take it (listed.test.ts above), a benchmark file may
            # not, since the harness reads such a file without the list.
            "bench_listed.timed.ts": 'import { _reset } from "../../../src/state";\n' + good,
            "bench_open.timed.ts": good + "export const bench_open = () => {\n"}
        # What the program does not check and its last line names: no bench_ function, a test, the test runner.
        unseen = {"bench_none.timed.ts": state + "export const helper = () => add(1, 2);\n",
                  "bench_tested.timed.ts": 'import { test, vi } from "vitest";\n' + good
                                           + 'test("a", () => { vi.useFakeTimers(); });\n'}
        for name, text in {**texts, **unseen}.items():
            (self.workspace / self.FOLDER / name).write_text(text)
        (self.workspace / self.FOLDER / "bench_state.ts").write_text(good)
        bench, other = self.FOLDER + "bench_state.timed.ts", self.FOLDER + "bench_state.ts"
        fine = self.write("good.test.ts", 'import { add } from "../../../src/state";', "add(0, 1)")
        member = self.write("member.test.ts", 'import { add } from "../../../src/state";', "add._calls")
        misnamed = "    invalid_path: a designed file is named <name>.test.ts, with lowercase letters, digits and underscores " \
                   "before .test.ts"
        # A leaf that is asked for no such file: the settings name no benchmark file, and a file so named is misnamed.
        self.assertNotIn("benchmark", json.loads((self.workspace / design_static_es.SETTINGS).read_text()))
        before = self.run_program(bench, fine, member, other)
        self.assertEqual((before[0], before[1][:-1]), (1, [
            bench + ": REFUSED before it would run", misnamed, fine + ": passes the rules before a run",
            member + ": REFUSED before it would run", "    private_name: names: _calls",
            other + ": REFUSED before it would run", misnamed]))
        (self.workspace / design_static_es.SETTINGS).write_text(design_static_es.settings(
            self.FOLDER, self.pattern, {"mylib"}, ".nanolize/external-names.txt", self.files, None, es_bench.pattern()))
        # A valid benchmark file passes, is told what was not checked of it, and is no refusal; every other
        # file is read as before.
        after = self.run_program(bench, fine, member, other)
        self.assertEqual(after, (1, [bench + ": passes the rules before a run", UNCHECKED, *before[1][2:]]))
        self.assertEqual(self.run_program(bench, fine), (0, [bench + ": passes the rules before a run", UNCHECKED,
                                                             fine + ": passes the rules before a run", before[1][-1]]))
        # What the program says of a benchmark file is what the harness refuses the same text for: the codes of
        # a test file's rules without the two that ask for a test and an assertion, each with its names.
        paths = [self.FOLDER + name for name in texts]
        refusals = {name: self.harness(self.FOLDER + name, text) for name, text in texts.items()}
        self.assertEqual([[item for item in found if re.fullmatch(r"[a-z_]+", item)] for found in refusals.values()],
                         [[], ["forbidden_import", "private_name"], ["private_name"], ["does_not_parse"]])
        self.assertEqual(refusals["bench_bad.timed.ts"][1], "imports: child_process")
        self.assertEqual(sorted(refusals["bench_bad.timed.ts"][3][len("names: "):].split(", ")), ["_calls", "_hidden"])
        self.assertEqual(refusals["bench_listed.timed.ts"], ["private_name", "names: _reset"])
        code, lines = self.run_program(*paths)
        self.assertEqual((code, lines[:-1]), (1, [line for name in texts for line in (
            *self.printed(self.FOLDER + name, refusals[name]), UNCHECKED)]))
        self.assertEqual(self.run_program(self.FOLDER + "bench_bad.timed.ts")[0], 1)
        # What its last line names is refused by the harness and passes here.
        for name, codes in (("bench_none.timed.ts", ["no_benchmark_function"]),
                            ("bench_tested.timed.ts", ["test_in_benchmark_file", "uses_test_runner"])):
            self.assertEqual([item for item in self.harness(self.FOLDER + name, unseen[name]) if re.fullmatch(r"[a-z_]+", item)], codes)
            self.assertEqual(self.run_program(self.FOLDER + name), (0, [
                self.FOLDER + name + ": passes the rules before a run", UNCHECKED, before[1][-1]]))
        # Its place is the leaf's directory, as a test file's is: a file so named elsewhere, one that is not
        # there, and a directory of that name.
        (self.workspace / "src").mkdir()
        (self.workspace / "src/bench_src.timed.ts").write_text(good)
        (self.workspace / self.FOLDER / "bench_folder.timed.ts").mkdir()
        self.assertEqual(self.harness("src/bench_src.timed.ts", good)[:1], ["invalid_or_taken_path"])
        self.assertEqual(self.run_program("src/bench_src.timed.ts", "nothere/bench_zz.timed.ts", self.FOLDER + "bench_folder.timed.ts"),
                         (1, ["src/bench_src.timed.ts: REFUSED before it would run",
                              "    invalid_path: write the file directly in " + self.FOLDER,
                              "nothere/bench_zz.timed.ts: REFUSED before it would run",
                              "    invalid_path: write the file directly in " + self.FOLDER,
                              self.FOLDER + "bench_folder.timed.ts: REFUSED before it would run",
                              "    unreadable: IsADirectoryError", before[1][-1]]))
        # The pattern is the one the gate of a benchmark file holds for the design's test runner, matched whole.
        jest = next(form for form in ecosystems.forms(ecosystems.NODE) if form["runner"] == "jest")
        self.assertEqual([json.loads(design_static_es.settings(self.FOLDER, self.pattern, benchmark=es_bench.pattern(form)))["benchmark"]
                          for form in (None, jest)], [r"bench_[a-z0-9_]+\.timed\.ts", r"bench_[a-z0-9_]+\.timed\.js"])
        # A name that is a benchmark file's but for its letters or its suffix (the other test runner's) is told
        # how a benchmark file of this design is named, in the toolkit's own word for it, and not that it is a
        # test file under a wrong name; the harness refuses its path.
        (self.workspace / self.FOLDER / "bench_State.timed.ts").write_text(good)
        vitest = next(form for form in ecosystems.forms(ecosystems.NODE) if form["runner"] == "vitest")
        for form, name in ((jest, "bench_state.timed.ts"), (vitest, "bench_State.timed.ts")):
            (self.workspace / design_static_es.SETTINGS).write_text(design_static_es.settings(
                self.FOLDER, self.pattern, {"mylib"}, benchmark=es_bench.pattern(form)))
            self.assertEqual(self.harness(self.FOLDER + name, good, form), ["invalid_or_taken_path"])
            self.assertEqual(self.run_program(self.FOLDER + name)[1][:2], [
                self.FOLDER + name + ": REFUSED before it would run",
                "    invalid_path: a benchmark file of this design is named %s, with lowercase letters, digits and underscores "
                "in <name>" % es_bench.file_name("<name>", form)])
        # A file of another name is a test file's or none, as before.
        self.assertEqual(self.run_program(other)[1][:2], [other + ": REFUSED before it would run", misnamed])

    def test_the_program_says_what_it_cannot_tell_of_a_name_that_is_no_path(self):
        # Which file the project's own name, an imports name or an alias leads to is read from the project's own
        # files, which the program does not have: it refuses a private export so imported, and says that the
        # harness may read it otherwise and which form passes both.
        alias = self.write("alias.test.ts", 'import { _reset } from "#state";', "_reset()")
        code, lines = self.run_program(alias)
        self.assertEqual((code, lines[:2]), (1, [alias + ": REFUSED before it would run", "    private_name: names: _reset"]))
        self.assertRegex(lines[2], r"^    \(not decided here: '#state' is no path\. .* import what starts with an "
                         r"underscore, or lies below a directory so named, by the path of its file\)$")
        public = self.write("public.test.ts", 'import { add } from "#state";', "add(0, 1)")  # nothing private: nothing to say
        self.assertEqual(self.run_program(public)[1][:1], [public + ": passes the rules before a run"])
        # Without the list (a file that cannot be read) every private name is refused, and the program says once
        # that it read no list, so that its refusal of a listed name is not taken for the harness's.
        (self.workspace / ".nanolize/external-names.txt").unlink()
        listed = self.write("listed.test.ts", 'import { _reset } from "../../../src/state";', "_reset()")
        self.assertEqual(self.run_program(listed, alias)[1][:5], [
            "(no list of the contract was read: a listed name is refused here as well)",
            listed + ": REFUSED before it would run", "    private_name: names: _reset",
            alias + ": REFUSED before it would run", "    private_name: names: _reset"])
        # In a job with no contract the settings name no list, and nothing is said of one.
        (self.workspace / design_static_es.SETTINGS).write_text(design_static_es.settings(self.FOLDER, self.pattern))
        self.assertEqual(self.run_program(listed)[1][:2], [listed + ": REFUSED before it would run",
                                                           "    private_name: names: _reset"])
        self.assertEqual(json.loads(design_static_es.settings(self.FOLDER, self.pattern, {"b", "a"})),
                         {"directory": self.FOLDER, "pattern": self.pattern, "owned": ["a", "b"]})


    def test_the_program_refuses_at_least_what_the_harness_refuses_with_the_tree(self):
        # The harness lays a name that is no path to its file with the project's own files, which the program
        # does not have. So the two differ, in one direction only: what the harness refuses the program refuses,
        # and where the program alone refuses, its line says that the harness may read the name otherwise. (The
        # test above compares the program with the rules without the tree, which is not how a design calls them.)
        (self.workspace / "package.json").write_text(json.dumps({"name": "mylib", "imports": {"#state": "./src/state.ts"}}))
        for name in ("src/state.ts", "src/_internal/helper.ts", "src/_internal/other.ts"):
            (self.workspace / name).parent.mkdir(parents=True, exist_ok=True)
            (self.workspace / name).write_text("export const add = 1;\n")
        self.tell(["src/_internal/helper.ts", "src/_internal/other.ts", "src/state.ts"],
                  self.listed + ["src/_internal/helper.ts:helper"], self.pattern)
        drafts = {
            "path.test.ts": ('import { _reset } from "../../../src/state";', "_reset()"),
            "below.test.ts": ('import { helper } from "../../../src/_internal/helper";', "helper()"),
            "alias.test.ts": ('import { _reset } from "#state";', "_reset()"),  # a listed export by a name that is no path
            "own.test.ts": ('import { helper } from "mylib/src/_internal/helper";', "helper()"),  # a listed file so named
            "secret.test.ts": ('import { _secret } from "#state";', "_secret()"),
            "other.test.ts": ('import { thing } from "mylib/src/_internal/other";', "thing()"),
            "member.test.ts": ('import { add } from "#state";', "add._calls")}
        seen = {}
        for name, draft in drafts.items():
            path = self.write(name, *draft)
            harness = self.rules(path, self.workspace)
            lines = self.run_program(path)[1][:-1]
            refused, noted = lines[0].endswith("REFUSED before it would run"), any("(not decided here" in line for line in lines)
            seen[name] = (bool(harness), refused, noted)
            for code in (item for item in harness if not item.startswith("names: ")):
                self.assertTrue(any(line.strip().startswith(code) for line in lines), (name, harness, lines))
        self.assertEqual(seen, {
            "path.test.ts": (False, False, False), "below.test.ts": (False, False, False),
            # The harness reads the name as its file and lets the listed thing pass; the program says it cannot tell.
            "alias.test.ts": (False, True, True), "own.test.ts": (False, True, True),
            # Refused by both; the program's line stands there too, since it cannot know which of the two it is.
            "secret.test.ts": (True, True, True), "other.test.ts": (True, True, True),
            "member.test.ts": (True, True, False)})


class JestProgramTests(ProgramWorkspace):
    """The same program in the workspace of a designer of Jest files: CommonJS files named <name>.test.js."""

    HEAD = ""

    def setUp(self):
        super().setUp()
        self.form = next(form for form in ecosystems.forms(ecosystems.NODE) if form["runner"] == "jest")
        self.tell(["src/_internal/other.js", "src/state.js"], ["src/state.js:_reset", "src/state.js:add"],
                  self.form["pattern"], ".test.js")

    def test_the_program_says_of_a_jest_file_what_the_harness_would_refuse_it_for(self):
        state = 'require("../../../src/state")'
        drafts = {
            "good.test.js": ("const { add } = %s;" % state, "add(0, 1)"),
            "listed.test.js": ("const { _reset } = %s;" % state, "_reset()"),
            "member.test.js": ("const reset = %s._reset;" % state, "reset()"),
            "clock.test.js": ("jest.useFakeTimers();", "1"),
            "secret.test.js": ('const { "_secret": secret } = %s;' % state, "secret()"),
            "again.test.js": ("const _reset = %s._reset;" % state, "_reset()"),
            "below.test.js": ('const { thing } = require("../../../src/_internal/other");', "thing()"),
            "mocked.test.js": ('const http = require("node:http");\njest.setMock("../../../src/state", {});\njest.retryTimes(3);', "1"),
            "whole.test.js": ("const real = jest.requireActual(name);", "1"),
            "file.test.js": ('test("s", () => { expect(1).toMatchSnapshot(); });', "1"),
            "inline.test.js": ('test("s", () => { expect(1).toMatchInlineSnapshot(); });', "1"),
            "valued.test.js": ('test("s", () => { expect(1).toMatchInlineSnapshot(`1`); });', "1"),
            # A string with a backslash is one the reader does not give: the rules raised on it, and the program
            # ended with a traceback and no line for the file.
            "bracket.test.js": ('const s = %s["\\u005fsecret"];' % state, "s()"),
            "key.test.js": ('const { "a\\nb": s } = %s;' % state, "s()"),
            "import.test.js": ('import { "a\\tb" as s } from "../../../src/state";', "s()")}
        paths = [self.write(name, *draft) for name, draft in drafts.items()]
        only = {"failing.test.js": 'test.failing("a", () => { expect(1).toBe(2); });\n',
                "skipped.test.js": 'xdescribe("s", () => {\n  test("a", () => { expect(1).toBe(1); });\n});\n',
                "focused.test.js": 'fdescribe("s", () => {\n  fit("a", () => { expect(1).toBe(1); });\n});\n'}
        for name, text in only.items():
            (self.workspace / self.FOLDER / name).write_text(text)
        paths += [self.FOLDER + name for name in only]
        code, lines = self.run_program(*paths)
        expected = [line for path in paths for line in self.printed(path, self.rules(path))]
        self.assertEqual((code, lines[:-1]), (1, expected))
        self.assertEqual([line for line in expected if not line.endswith("passes the rules before a run")], [
            self.FOLDER + "secret.test.js: REFUSED before it would run", "    private_name: names: _secret",
            self.FOLDER + "again.test.js: REFUSED before it would run", "    private_name: names: _reset",
            self.FOLDER + "below.test.js: REFUSED before it would run", "    private_name: names: ../../../src/_internal/other",
            self.FOLDER + "mocked.test.js: REFUSED before it would run", "    forbidden_call: calls: jest.setMock, jest.retryTimes",
            "    forbidden_import: imports: node:http",
            self.FOLDER + "whole.test.js: REFUSED before it would run", "    forbidden_import: imports: a name only a run knows (line 1)",
            self.FOLDER + "file.test.js: REFUSED before it would run", "    forbidden_call: calls: .toMatchSnapshot",
            self.FOLDER + "inline.test.js: REFUSED before it would run",
            "    forbidden_call: calls: .toMatchInlineSnapshot (without its value)",
            self.FOLDER + "bracket.test.js: REFUSED before it would run", "    private_name: names: an export named with a backslash",
            self.FOLDER + "key.test.js: REFUSED before it would run", "    private_name: names: an export named with a backslash",
            self.FOLDER + "import.test.js: REFUSED before it would run", "    private_name: names: an export named with a backslash",
            self.FOLDER + "failing.test.js: REFUSED before it would run", "    no_test_function",
            self.FOLDER + "skipped.test.js: REFUSED before it would run", "    no_test_function"])
        # A file is named as a Jest file is. The program was told a vitest file's pattern in a design of Jest
        # files, and said of every file of such a design that it had to be named <name>.test.ts.
        (self.workspace / self.FOLDER / "typed.test.ts").write_text(self.BODY % "1")
        self.assertEqual(self.run_program(self.FOLDER + "typed.test.ts")[1][:2], [
            self.FOLDER + "typed.test.ts: REFUSED before it would run",
            "    invalid_path: a designed file is named <name>.test.js, with lowercase letters, digits and underscores "
            "before .test.js"])
        self.assertEqual(json.loads((self.workspace / design_static_es.SETTINGS).read_text())["ending"], ".test.js")
        self.assertNotIn("ending", json.loads(design_static_es.settings(self.FOLDER, self.pattern)))

    def test_the_program_holds_a_benchmark_file_of_a_design_of_jest_files_as_the_harness_does(self):
        # Such a design names its benchmark files bench_<name>.timed.js. A CommonJS file so named is held to the
        # rules a test file's imports, calls and names obey, as the harness holds it, and is told what is not
        # checked of it; a file under the name a design of the other test runner gives one is told how a
        # benchmark file of this design is named. (It was told that a designed file is named <name>.test.js.)
        from nanolize import es_bench
        (self.workspace / design_static_es.SETTINGS).write_text(design_static_es.settings(
            self.FOLDER, self.pattern, {"mylib"}, ".nanolize/external-names.txt", self.files, ".test.js",
            es_bench.pattern(self.form)))
        good = ('const { add } = require("../../../src/state");\n\n// Adds two numbers.\n'
                "function bench_add() { return add(1, 2); }\nmodule.exports = { bench_add };\n")
        texts = {"bench_state.timed.js": good,
                 "bench_bad.timed.js": 'const { execSync } = require("child_process");\n' + good.replace("add(1, 2)", "add._calls")}
        for name, text in {**texts, "bench_state.timed.ts": good}.items():
            (self.workspace / self.FOLDER / name).write_text(text)
        refusals = {name: self.harness(self.FOLDER + name, text, self.form) for name, text in texts.items()}
        self.assertEqual(refusals, {"bench_state.timed.js": [], "bench_bad.timed.js": [
            "forbidden_import", "imports: child_process", "private_name", "names: _calls"]})
        other = self.FOLDER + "bench_state.timed.ts"
        self.assertEqual(self.harness(other, good, self.form), ["invalid_or_taken_path"])
        code, lines = self.run_program(*(self.FOLDER + name for name in texts), other)
        self.assertEqual((code, lines[:-1]), (1, [
            *(line for name in texts for line in (*self.printed(self.FOLDER + name, refusals[name]), UNCHECKED)),
            other + ": REFUSED before it would run",
            "    invalid_path: a benchmark file of this design is named %s, with lowercase letters, digits and underscores "
            "in <name>" % es_bench.file_name("<name>", self.form)]))
        self.assertEqual(self.run_program(self.FOLDER + "bench_state.timed.js")[0], 0)

    def test_the_program_says_what_it_cannot_tell_of_a_name_a_require_loads(self):
        # As for an import: a private export that a require takes by a name that is no path is refused here
        # whatever the list says, and the program says that the harness may read it otherwise.
        (self.workspace / "package.json").write_text(json.dumps({"name": "mylib", "imports": {"#state": "./src/state.js"}}))
        (self.workspace / "src").mkdir()
        (self.workspace / "src/state.js").write_text("exports.add = 1;\n")
        seen = {}
        for name, lines, used in (("path.test.js", 'const { _reset } = require("../../../src/state");', "_reset()"),
                                  ("alias.test.js", 'const { _reset } = require("#state");', "_reset()"),
                                  ("member.test.js", 'const reset = require("#state")._reset;', "reset()"),
                                  ("secret.test.js", 'const { _secret } = require("#state");', "_secret()"),
                                  ("public.test.js", 'const { add } = require("#state");', "add")):
            path = self.write(name, lines, used)
            harness = self.rules(path, self.workspace)
            lines = self.run_program(path)[1][:-1]
            seen[name] = (bool(harness), lines[0].endswith("REFUSED before it would run"),
                          any("(not decided here: '#state' is no path" in line for line in lines))
        self.assertEqual(seen, {"path.test.js": (False, False, False), "alias.test.js": (False, True, True),
                                "member.test.js": (False, True, True), "secret.test.js": (True, True, True),
                                "public.test.js": (False, False, False)})
        # And of a loading call of Jest by such a name: the rule on private names reads its path too, and the
        # program refused it without its line (a file the list fixes whole, below a directory that is private).
        (self.workspace / "src/_internal").mkdir()
        (self.workspace / "src/_internal/whole.js").write_text("module.exports = 1;\n")
        self.tell(self.files + ["src/_internal/whole.js"], self.listed + ["src/_internal/whole.js:="], self.pattern,
                  ".test.js")
        path = self.write("actual.test.js", 'const whole = jest.requireActual("mylib/src/_internal/whole");', "whole")
        self.assertEqual(self.rules(path, self.workspace), [])
        lines = self.run_program(path)[1]
        self.assertEqual(lines[:2], [path + ": REFUSED before it would run", "    private_name: names: mylib/src/_internal/whole"])
        self.assertIn("(not decided here: 'mylib/src/_internal/whole' is no path", lines[2])


class PlacedProgramTests(ProgramWorkspace):
    """The same program for a leaf whose designed files stand elsewhere than under tests/nanolize_contracts/
    (leaf_test_design.places: a directory of that name beside the project's own tests or source, where the
    project's test runner collects no file of the first). What the program lets pass there and what it
    refuses is what the harness does, for a file's place and for its text, for a vitest file and for a
    Jest file; and what the program says of itself names no directory a placed leaf does not have."""

    PLACE = "src/domain/nanolize_contracts/"
    FOLDER = PLACE + "state/"
    UP = "../../"  # from a file of the leaf's directory to src/domain

    def setUp(self):
        super().setUp()
        self.assertEqual(leaf_test_design._directory("state", self.PLACE), self.FOLDER)  # as the design names it
        original = tempfile.TemporaryDirectory()  # the original's tree, which holds no draft
        self.addCleanup(original.cleanup)
        self.tree = Path(original.name)
        (self.tree / "package.json").write_text(json.dumps({"name": "mylib"}))

    def told(self, form, suffix):
        """The workspace as a design of files of ``form`` leaves it for this leaf: the list, the settings."""
        files = [name + suffix for name in ("src/domain/_held/other", "src/domain/state", "src/shared/util")]
        self.tell(files, [files[1] + ":_reset", files[1] + ":add", files[2] + ":join"], form["pattern"],
                  form["name"].replace("{stem}", ""))

    def harness(self, path, form):
        """What the harness refuses the workspace's file at ``path`` for before it runs it, for this leaf."""
        test = {"path": path, "content": (self.workspace / path).read_text()}
        return leaf_test_design._proposal_reasons(test, "state", self.tree, set(), {"mylib"}, ecosystems.NODE, self.listed,
                                                  self.files, form, self.PLACE)

    def test_the_program_and_the_harness_say_the_same_of_a_file_that_stands_elsewhere(self):
        vitest, jest = (next(form for form in ecosystems.forms(ecosystems.NODE) if form["runner"] == runner)
                        for runner in ("vitest", "jest"))
        state, util, held = self.UP + "state", self.UP + "../shared/util", self.UP + "_held/other"
        drafts = {
            "vitest": (".ts", 'import { expect, test } from "vitest";\n', {
                "good": ('import { add } from "%s";' % state, "add(0, 1)"),
                "listed": ('import { _reset } from "%s";' % state, "_reset()"),
                "shared": ('import { join } from "%s";' % util, "join()"),
                "secret": ('import { _secret } from "%s";' % state, "_secret()"),
                "below": ('import { thing } from "%s";' % held, "thing()"),
                # The path a file of the usual directory would write: it leads nowhere from here.
                "usual": ('import { _reset } from "../../../src/domain/state";', "_reset()"),
                "mocked": ('import { vi } from "vitest";\nimport http from "node:http";\nvi.mock("%s");' % state, "1")}),
            "jest": (".js", "", {
                "good": ('const { add } = require("%s");' % state, "add(0, 1)"),
                "listed": ('const { _reset } = require("%s");' % state, "_reset()"),
                "shared": ('const join = require("%s").join;' % util, "join()"),
                "secret": ('const { _secret } = require("%s");' % state, "_secret()"),
                "below": ('const { thing } = require("%s");' % held, "thing()"),
                "usual": ('const { _reset } = require("../../../src/domain/state");', "_reset()"),
                "mocked": ('const http = require("node:http");\njest.setMock("%s", {});' % state, "1")})}
        for form in (vitest, jest):
            suffix, self.HEAD, texts = drafts[form["runner"]]
            ending = form["name"].replace("{stem}", "")
            self.told(form, suffix)
            paths = [self.write(name + ending, *draft) for name, draft in texts.items()]
            code, lines = self.run_program(*paths)
            expected, refused = [], {}
            for path in paths:
                wanted = self.printed(path, self.harness(path, form))
                expected += wanted
                refused[path[len(self.FOLDER):-len(ending)]] = [line[4:] for line in wanted[1:]]
            with self.subTest(runner=form["runner"]):
                self.assertEqual((code, lines[:-1]), (1, expected))
                self.assertEqual(refused, {
                    "good": [], "listed": [], "shared": [], "secret": ["private_name: names: _secret"],
                    "below": ["private_name: names: " + held], "usual": ["private_name: names: _reset"],
                    "mocked": ["forbidden_call: calls: " + ("vi.mock" if form is vitest else "jest.setMock"),
                               "forbidden_import: imports: node:http"]})
                # The contract's own gate reads the file from where it stands, as the rules before a run do.
                good = {"path": paths[0], "content": (self.workspace / paths[0]).read_text()}
                self.assertEqual(leaf_test_design._es_contract_reasons(good, self.files, self.listed, self.tree), [])
                self.assertEqual(design_static_es.uses(good["content"], good["path"], self.files, self.tree),
                                 [self.files[1] + ":add"])
            # A file's place and name: the harness's code for a path that is none of this leaf's and the program's
            # line for it come for the same paths. The usual directory is no place of a leaf that stands elsewhere.
            text = (self.workspace / paths[0]).read_text()
            places = {self.FOLDER + "fine" + ending: False,
                      "tests/nanolize_contracts/state/fine" + ending: True,  # where a leaf's files usually stand
                      self.PLACE + "fine" + ending: True,                    # in the place, in no leaf's directory
                      self.FOLDER + "deep/fine" + ending: True,              # below the leaf's directory
                      "src/domain/fine" + ending: True,                      # beside the source itself
                      self.FOLDER + "Fine" + ending: True,                   # in its directory, named otherwise
                      self.FOLDER + "fine" + (".test.js" if form is vitest else ".test.ts"): True}  # the other runner's name
            for path, wrong in places.items():
                (self.workspace / path).parent.mkdir(parents=True, exist_ok=True)
                (self.workspace / path).write_text(text)
                said = self.run_program(path)[1]
                with self.subTest(runner=form["runner"], path=path):
                    self.assertEqual(("invalid_or_taken_path" in self.harness(path, form),
                                      any(line.startswith("    invalid_path: ") for line in said)), (wrong, wrong))
                    self.assertEqual(said[0].endswith("passes the rules before a run"), not wrong)
            self.assertIn("    invalid_path: write the file directly in " + self.FOLDER,
                          self.run_program("tests/nanolize_contracts/state/fine" + ending)[1])

    def test_what_the_program_says_of_itself_holds_for_a_leaf_that_stands_elsewhere(self):
        # The program's head showed a file of the usual directory as the call's example, which is no file of a
        # leaf whose design put it beside the project's own tests. It names the payload's directory and the
        # file that holds it, and so does the module's own head.
        program = ast.get_docstring(ast.parse(design_static_es.script()))
        self.assertIn("python3 " + design_static_es.SCRIPT + " <directory>/<file> ...", program)
        self.assertIn("<directory> is the payload's directory, where this leaf's files are written ("
                      + design_static_es.SETTINGS + " names it).", program)
        module = ast.get_docstring(ast.parse(Path(design_static_es.__file__).read_text()))
        for head in (program, module):
            self.assertNotIn(leaf_test_design.DESIGNED_TESTS + "<leaf>", head)
        self.assertEqual(json.loads((self.workspace / design_static_es.SETTINGS).read_text())["directory"], self.FOLDER)
        # What the catalog tells a designer of the program names no directory either: the paths of its files.
        from nanolize import prompts
        said = prompts.text("test_designer.node")
        self.assertIn("python3 " + design_static_es.SCRIPT + " followed by the paths of your files", said)
        self.assertNotIn(leaf_test_design.DESIGNED_TESTS, said)


class CommonJsTests(unittest.TestCase):
    """The rules for a file that takes the project with ``require``: a Jest file of a CommonJS project."""

    PATH = "tests/nanolize_contracts/state/adds.test.js"
    FILES = ["src/_internal/helper.js", "src/_internal/other.js", "src/calc.js", "src/state.js", "src/whole.js"]
    LISTED = ["src/_internal/helper.js:helper", "src/calc.js:default", "src/state.js:_reset", "src/state.js:add",
              "src/whole.js:="]
    TEST = 'test("a", () => { expect(%s).toBe(1); });\n'
    STATE, WHOLE, CALC = '"../../../src/state"', '"../../../src/whole"', '"../../../src/calc"'

    def gate(self, lines, used="1", listed=LISTED, path=PATH):
        return design_static_es.static_reasons(lines + "\n" + self.TEST % used, frozenset(), path, listed,
                                               self.FILES if listed is not None else ())

    def contract(self, lines, used="1", root=None):
        test = {"path": self.PATH, "content": lines + "\n" + self.TEST % used}
        return leaf_test_design._es_contract_reasons(test, self.FILES, self.LISTED, root)[1:]

    def test_a_listed_export_that_a_require_takes_is_no_private_name(self):
        # A CommonJS file takes an export in two forms, and its designer is told that a listed export is public
        # whatever it is named. Both were refused for one that starts with an underscore: the pattern as a name
        # alone between braces, the member as a member (the rule knew the names of an import statement alone).
        taken = (('const { _reset } = require(%s);' % self.STATE, "_reset()"),
                 ('const { add, _reset } = require(%s);' % self.STATE, "_reset(add)"),
                 ('let { _reset: reset } = require(%s);' % self.STATE, "reset()"),
                 ('const { "_reset": reset } = require(%s);' % self.STATE, "reset()"),
                 ('const { _reset: _reset } = require(%s);' % self.STATE, "_reset()"),
                 ('const reset = require(%s)._reset;' % self.STATE, "reset()"),
                 ('const reset = require(%s)["_reset"];' % self.STATE, "reset()"),
                 ("", "require(%s)._reset()" % self.STATE),
                 ("", "(() => { const { _reset } = require(%s); return _reset(); })()" % self.STATE))
        for lines, used in taken:
            with self.subTest(lines=lines, used=used):
                self.assertEqual(self.gate(lines, used), [])
                # Without a contract, and for an export its list does not name, each form is a private name: also
                # the two that write the name as a string, which no rule read (a quoted key is no name, and
                # brackets were the whole module).
                self.assertEqual(self.gate(lines, used, listed=None), ["private_name", "names: _reset"])
                self.assertEqual(self.gate(lines.replace("_reset", "_secret"), used.replace("_reset", "_secret")),
                                 ["private_name", "names: _secret"])
        # Nowhere else. The file declares the name again; it writes it alone between braces where no require is
        # taken apart; it is a member of anything but the require itself; the binding has a private name of
        # the file's own; the pattern is more than names, so that the text does not say which export it takes.
        for lines, used, named in (
                ('const _reset = require(%s)._reset;' % self.STATE, "_reset()", "_reset"),
                ('const { _reset } = require(%s);\nconst again = { _reset };' % self.STATE, "1", "_reset"),
                ('const { add } = require(%s);\nconst { _reset } = add;' % self.STATE, "1", "_reset"),
                ('const state = require(%s);' % self.STATE, "state._reset()", "_reset"),
                ('const { _reset } = require(%s);' % self.STATE, "add._reset()", "_reset"),
                ('const { add: _mine } = require(%s);' % self.STATE, "1", "_mine"),
                ('const { _reset: _mine } = require(%s);' % self.STATE, "1", "_mine"),
                ('const { _reset = 1 } = require(%s);' % self.STATE, "1", "_reset"),
                ('const { _reset, ...rest } = require(%s);' % self.STATE, "1", "_reset"),
                ('let _reset;\n({ _reset } = require(%s));' % self.STATE, "1", "_reset"),
                # A member of the one value a file exports whole is a member: the list names none.
                ('const { _hidden } = require(%s);' % self.WHOLE, "1", "_hidden"),
                ("", "require(%s)._hidden" % self.WHOLE, "_hidden")):
            with self.subTest(lines=lines, used=used):
                self.assertEqual(self.gate(lines, used), ["private_name", "names: " + named])
        # The path a require loads is no private path where the list names an export of its file.
        below = 'const { helper } = require("../../../src/_internal/helper");'
        self.assertEqual(self.gate(below, "helper()"), [])
        self.assertEqual(self.gate(below, "helper()", listed=None), ["private_name", "names: ../../../src/_internal/helper"])
        self.assertEqual(self.gate('const other = jest.requireActual("../../../src/_internal/other");'),
                         ["private_name", "names: ../../../src/_internal/other"])
        # What this gate lets pass, the contract gate does not refuse.
        for lines, used in taken:
            self.assertEqual(self.contract(lines, used), [], lines)

    def test_a_name_the_reader_does_not_give_is_refused_and_no_rule_raises_on_it(self):
        # The reader gives a string that holds a backslash no value. Where such a string names an export (after
        # a require between brackets, as a quoted key of its pattern, in an import statement), both gates
        # raised on it, and with them the step that designs the tests. It may be any name, so it is refused as
        # one that is private, and to the contract gate such a load is the whole module.
        for lines in ('const s = require(%s)["it\\\'s"];' % self.STATE, 'const s = require(%s)["\\u005freset"];' % self.STATE,
                      'const { "a\\nb": s } = require(%s);' % self.STATE, 'const { "\\x5freset": s, add } = require(%s);' % self.STATE,
                      'import { "a\\tb" as s } from %s;' % self.STATE, 'import { add, "\\u005freset" as s } from %s;' % self.STATE):
            with self.subTest(lines=lines):
                for path in (self.PATH, self.PATH.replace(".js", ".ts")):
                    self.assertEqual(self.gate(lines, "s", path=path), ["private_name", "names: " + design_static_es.UNREAD_NAME])
                    self.assertEqual(self.gate(lines, "s", listed=None, path=path),
                                     ["private_name", "names: " + design_static_es.UNREAD_NAME])
                self.assertEqual(self.contract(lines, "s"), ["not in the external contract: src/state.js:*"])
                self.assertEqual(design_static_es.uses(lines + "\n" + self.TEST % "s", self.PATH, self.FILES), ["src/state.js:*"])
        self.assertLess(len(design_static_es.UNREAD_NAME), 40)

    def test_what_stands_inside_the_call_of_a_require_is_read_like_the_rest_of_the_file(self):
        # The text in which a require names what it takes is its pattern's braces, or the member after the call,
        # and nothing else: the rule on private names passed over everything up to the end of the call, so that a
        # private name written inside its parentheses (which the runtime evaluates) was read by no rule.
        for lines, named in (
                ('const lib = require(%s).add;\nlet s;\nconst { add } = require(%s, (s = lib._secret));' % (self.STATE, self.STATE), "_secret"),
                ('const lib = require(%s).add;\nlet s;\nconst plus = require(%s, (s = lib._secret)).add;' % (self.STATE, self.STATE), "_secret"),
                ('const lib = require(%s).add;\nlet s;\nconst plus = require(%s, (s = lib._secret))["add"];' % (self.STATE, self.STATE), "_secret"),
                ('const { add } = require(%s, (() => { const _mine = 1; return _mine; })());' % self.STATE, "_mine"),
                ('const { _reset } = require(%s, _other);' % self.STATE, "_other")):
            with self.subTest(lines=lines):
                self.assertEqual(self.gate(lines), ["private_name", "names: " + named])
                self.assertEqual(self.gate(lines, listed=None)[0], "private_name")
        # The listed name of the pattern itself is still no private name, and is read where it is used.
        self.assertEqual(self.gate('const { _reset } = require(%s, 1);' % self.STATE, "_reset()"), [])

    def test_a_pattern_names_what_a_require_takes_only_where_nothing_follows_the_call(self):
        # Where the expression goes on after the call, the pattern takes its names out of another value: a
        # listed name passed both gates for what is not that export (a member of an export the list does not
        # name). The require is then the whole module, and the pattern's names are the file's own.
        outside = ["not in the external contract: src/state.js:*"]
        for more in ("?.hidden", '["hid" + "den"]', "[key]", "()", "(1)", "`x`", " ?? other", " || other", " ? other : more",
                     " as any", "!", "\n(1)", "\n[0]", "\n`x`", "\n?.hidden", "\n|| other", "\ninstanceof Object"):
            with self.subTest(more=more):
                private = 'const { _reset } = require(%s)%s;' % (self.STATE, more)
                self.assertEqual(self.gate(private, "_reset"), ["private_name", "names: _reset"])
                self.assertEqual(self.contract(private, "_reset"), outside)
                self.assertEqual(self.contract('const { add } = require(%s)%s;' % (self.STATE, more), "add"), outside)
        # A member that is read names the export whatever follows it, and what is then taken apart is the export's.
        self.assertEqual(self.contract('const { deep } = require(%s).add;' % self.STATE, "deep"), [])
        self.assertEqual(self.contract('const { deep } = require(%s).hidden;' % self.STATE, "deep"),
                         ["not in the external contract: src/state.js:hidden"])
        self.assertEqual(self.gate('const { _reset } = require(%s).add;' % self.STATE), ["private_name", "names: _reset"])
        # Nothing follows: the end of the statement, written or not, the next name of the declaration, the end
        # of a block.
        for lines in ('const { _reset } = require(%s);', 'const { _reset } = require(%s)\nconst other = 1',
                      'const { _reset } = require(%s)\n"use strict"', 'const { _reset } = require(%s), other = 1;',
                      'beforeAll(() => { const { _reset } = require(%s) });', 'const { _reset } = require(%s)',
                      # In a file without semicolons the language also ends the statement before these, on the
                      # next line (read as more of the expression, they made the require a whole namespace).
                      'let count = 0\nconst { _reset } = require(%s)\n++count', 'let count = 0\nconst { _reset } = require(%s)\n--count',
                      'const { _reset } = require(%s)\n!function () {}()', 'const { _reset } = require(%s)\n{ let inner = 1; }'):
            with self.subTest(lines=lines):
                self.assertEqual(self.gate(lines % self.STATE, "_reset"), [])
                self.assertEqual(self.contract(lines % self.STATE, "_reset"), [])
        # What the shared sentences say of the forms that are a whole namespace: assigned, or not first.
        for lines in ('let add;\nbeforeEach(() => { ({ add } = require(%s)); });', 'const other = 1, { add } = require(%s);'):
            self.assertEqual(self.contract(lines % self.STATE, "add"), outside)
        self.assertEqual(self.contract('let add;\nbeforeEach(() => { add = require(%s).add; });' % self.STATE, "add"), [])
        told = leaf_test_design._designer_prompt(60, graph=True, kind=ecosystems.NODE, runner="jest")
        for words in ("where the pattern is the first thing declared and nothing follows the call",
                      "a pattern that is assigned and not declared (({ add } = require(path)); write add = require(path).add where "
                      "a test takes the export again)",
                      "a pattern after whose require the expression goes on (require(path)?.inner, require(path)(), "
                      "require(path) || other)",
                      "a require() in any form but const { name } = require(path); and require(path).name"):
            self.assertEqual(told.count(words), 1, words)

    def test_the_name_a_require_s_pattern_gives_a_refused_thing_is_followed_like_an_import_s(self):
        # "Under another name an import gives it", and a CommonJS file imports with require: the rule followed
        # the names of import statements alone.
        state = 'const { add } = require(%s);\n' % self.STATE
        self.assertEqual(self.gate(state + 'const { spyOn: watch } = require("jest-mock");\nwatch(add, "call");'),
                         ["forbidden_call", "calls: watch"])
        self.assertEqual(self.gate('const { jest: j } = require("@jest/globals");\nconst { mock: put } = j;\nput(%s);' % self.STATE),
                         ["forbidden_call", "calls: j (as a value)"])
        self.assertEqual(self.gate('const { jest: j } = require("@jest/globals");\nj.setMock(%s, {});' % self.STATE),
                         ["forbidden_call", "calls: j.setMock"])
        # The binding itself is no use of the object, as in an import statement, and what is allowed of jest is
        # allowed under the name.
        for lines in ('const { jest } = require("@jest/globals");\njest.useFakeTimers();',
                      'const { jest: j, expect: e } = require("@jest/globals");\nj.useFakeTimers();'):
            self.assertEqual(self.gate(lines), [])
        self.assertEqual(self.gate('const { jest } = require("@jest/globals");\nconst { mock } = jest;'),
                         ["forbidden_call", "calls: jest (as a value)"])

    def test_what_a_require_takes_is_held_to_the_contract_like_the_names_of_an_import(self):
        outside = "not in the external contract: "
        for lines, beyond in (
                ('const { add } = require(%s);' % self.STATE, None),
                ('const add = require(%s).add;' % self.STATE, None),
                ('const add = require(%s)["add"];' % self.STATE, None),
                ('const { other } = require(%s);' % self.STATE, "src/state.js:other"),
                ('const other = require(%s)["other"];' % self.STATE, "src/state.js:other"),     # (before: the whole module)
                # Kept whole, passed on, or taken apart by more than names: the whole namespace, which no list holds.
                ('const state = require(%s);' % self.STATE, "src/state.js:*"),
                ('use(require(%s));' % self.STATE, "src/state.js:*"),
                ('const { add, ...rest } = require(%s);' % self.STATE, "src/state.js:*"),
                ('const state = jest.requireActual(%s);' % self.STATE, "src/state.js:*"),
                # default is the export of that name: what a file compiled from an ES module gives a require.
                ('const calc = require(%s).default;' % self.CALC, None),
                ('const { default: calc } = require(%s);' % self.CALC, None),
                ('const state = require(%s).default;' % self.STATE, "src/state.js:default"),
                ('const { add } = require(%s);' % self.CALC, "src/calc.js:add")):
            with self.subTest(lines=lines):
                self.assertEqual(self.contract(lines), [outside + beyond] if beyond else [])
        # A file the list writes path:= exports one value, and a require gives that value: whole, or taken
        # apart, where a name is a member of it. Taken apart it was read as an export beside the value and
        # refused, though the same file kept whole passed, and the pattern had passed while every require was
        # the whole module. An import statement names exports, and is held to its names as before.
        for lines in ('const whole = require(%s);', 'const { add } = require(%s);', 'const add = require(%s).add;',
                      'const { add, ...rest } = require(%s);', 'const whole = jest.requireActual(%s);',
                      'import whole from %s;', 'import * as whole from %s;'):
            with self.subTest(lines=lines):
                self.assertEqual(self.contract(lines % self.WHOLE), [])
        self.assertEqual(self.contract('import { add } from %s;' % self.WHOLE), [outside + "src/whole.js:add"])
        text = 'const { add } = require(%s);\n' % self.WHOLE + self.TEST % "1"
        self.assertEqual(design_static_es.uses(text, self.PATH, self.FILES), ["src/whole.js:add"])
        self.assertEqual(design_static_es.uses(text, self.PATH, self.FILES, whole={"src/whole.js"}), ["src/whole.js:*"])

    def test_jests_clock_passes_and_jests_own_package_is_a_package(self):
        # Fake timers replace the platform's clock and not the project's code: allowed, as vitest's are.
        clock = ("jest.useFakeTimers();\njest.setSystemTime(0);\njest.advanceTimersByTime(5);\njest.runAllTimers();\n"
                 "jest.runOnlyPendingTimers();\njest.clearAllTimers();\njest.useRealTimers();\nconst seen = jest.fn();\n")
        self.assertEqual(self.gate(clock, "jest.getTimerCount() + 1"), [])
        # Where a Jest file is loaded as an ES module it takes jest from @jest/globals, which the project's
        # package.json does not list (it lists jest): to the contract gate that was a name that may be the
        # project's own and leads to no file of the contract, in a project without a lock file.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "package.json").write_text(json.dumps({"name": "mylib", "devDependencies": {"jest": "^29"}}))
            lines = 'import { expect, jest, test } from "@jest/globals";\nimport { add } from %s;\njest.useFakeTimers();' % self.STATE
            self.assertEqual(self.gate(lines, "add"), [])
            self.assertEqual(self.contract(lines, "add", root), [])
            self.assertRegex(self.contract('import { thing } from "unlisted-package";', "1", root)[0], "unlisted-package \\(the project")
            # A vitest file's own runner is such a package too, in a project that lists it nowhere.
            typed = {"path": self.PATH.replace(".js", ".ts"), "content": 'import { expect, test, vi } from "vitest";\n' + self.TEST % "1"}
            self.assertEqual(leaf_test_design._es_contract_reasons(typed, self.FILES, self.LISTED, root), [])
        # The designer is told what the gate does, in words that name neither runner: a designer of Jest files
        # read that vitest is a package its project lists.
        for runner in (None, "jest"):
            told = leaf_test_design._designer_prompt(60, graph=True, kind=ecosystems.NODE, runner=runner)
            self.assertEqual(told.count("(the package that gives a file the names of the design's own test runner is a package "
                                        "whatever the project lists)"), 1)
            self.assertNotIn("vitest itself is one", told)

    def test_an_inline_snapshot_passes_only_with_its_value_written_as_its_last_argument(self):
        # The value was looked for in the text between the call's parentheses, where a quote inside a comment
        # looked like one, and an inline matcher reached with brackets is a call the reader does not list: both
        # passed without a value, which the first run then writes. The value is read from the file's tokens: the
        # last argument is one string or one template.
        def gate(call, path):
            return design_static_es.static_reasons(
                'const { add } = require(%s);\ntest("a", () => { expect(add(1, 2))%s; });\n' % (self.STATE, call), frozenset(), path)
        for path in (self.PATH, self.PATH.replace(".js", ".ts")):
            for call in (".toMatchInlineSnapshot(`3`)", '.toMatchInlineSnapshot("3")', ".toMatchInlineSnapshot('3',)",
                         ".toMatchInlineSnapshot(\n  // the sum\n  `3`\n)", ".toMatchInlineSnapshot({ a: expect.any(Number) }, `3`)",
                         ".toMatchInlineSnapshot(`3` /* 'x' */, )", '.toThrowErrorMatchingInlineSnapshot(`"bad"`)'):
                with self.subTest(path=path, call=call):
                    self.assertEqual(gate(call, path), [])
            for call in (".toMatchInlineSnapshot()", ".toMatchInlineSnapshot(\n // 'x'\n)", ".toMatchInlineSnapshot(/* `3` */)",
                         ".toMatchInlineSnapshot(value)",
                         ".toMatchInlineSnapshot(String(add(1, 2)) + '')", ".toMatchInlineSnapshot({ a: expect.any(Number) })",
                         ".toMatchInlineSnapshot(`3`, other)", ".toThrowErrorMatchingInlineSnapshot(\n// `x`\n)"):
                with self.subTest(path=path, call=call):
                    self.assertEqual(gate(call, path), ["forbidden_call", "calls: " + call.split("(")[0] + " (without its value)"])
            for name in design_static_es.INLINE_SNAPSHOTS:  # reached with brackets: refused whatever it is given
                for given in ("", "`3`"):
                    self.assertEqual(gate("['%s'](%s)" % (name, given), path), ["forbidden_call", 'calls: ["%s"]' % name])
            # In any other form than a member that is called plainly, nothing reads what the matcher is given: it
            # passed without a value where it was called optionally, through call, in parentheses, under another
            # name or out of a pattern, and through brackets that hold its name as a template or with an escape.
            matcher = ".toMatchInlineSnapshot"
            for call, said in ((matcher + "?.()", matcher + "?.()"), (matcher + ".call(null)", matcher + ".call"),
                               (matcher + ".bind(null)()", matcher + ".bind"), ("[`toMatchInlineSnapshot`]()", '["toMatchInlineSnapshot"]'),
                               ('["toMatch\\u0049nlineSnapshot"]()', '["toMatchInlineSnapshot"]')):
                with self.subTest(path=path, call=call):
                    self.assertEqual(gate(call, path), ["forbidden_call", "calls: " + said])
            for text, said in (("(expect(add(1, 2)).toMatchInlineSnapshot)();", matcher + " (as a value)"),
                               ("const kept = expect(add(1, 2)).toMatchInlineSnapshot;\n  kept();", matcher + " (as a value)"),
                               ("const { toMatchInlineSnapshot: kept } = expect(add(1, 2));\n  kept();",
                                "toMatchInlineSnapshot (as a value)")):
                with self.subTest(path=path, text=text):
                    self.assertEqual(design_static_es.static_reasons(
                        'const { add } = require(%s);\ntest("a", () => { expect(1).toBe(1); %s });\n' % (self.STATE, text),
                        frozenset(), path), ["forbidden_call", "calls: " + said])
            # A template that computes what it holds is no value written in the file; one that only writes the
            # two signs of a substitution, escaped, is.
            self.assertEqual(gate(".toMatchInlineSnapshot(`${add(1, 2)}`)", path),
                             ["forbidden_call", "calls: .toMatchInlineSnapshot (without its value)"])
            self.assertEqual(gate(".toMatchInlineSnapshot(`costs \\${3}`)", path), [])
            self.assertEqual(gate(".resolves.toMatchInlineSnapshot(`3`)", path), [])
        typed = self.PATH.replace(".js", ".ts")
        self.assertEqual(gate(".toMatchInlineSnapshot!()", typed), ["forbidden_call", "calls: .toMatchInlineSnapshot (as a value)"])
        self.assertEqual(gate(".toMatchInlineSnapshot<string>(`3`)", typed), [])
        told = leaf_test_design._designer_prompt(60, kind=ecosystems.NODE, runner="jest")
        self.assertIn("called plainly by its name with its value written as the last argument of the call, one string or one "
                      "template without a substitution: in any other form it is refused as well", told)

    def test_a_forbidden_name_between_brackets_is_read_also_where_it_is_written_with_an_escape(self):
        # The reader gives a string that holds a backslash no value, and the rule on brackets compared that
        # value: the name written with an escape, or as a template, passed where the plain string is refused.
        def gate(body, path=self.PATH):
            return design_static_es.static_reasons(
                'const { add } = require(%s);\ntest("a", () => { expect(add(1, 2)).toBe(3); %s });\n' % (self.STATE, body),
                frozenset(), path)[:2]
        for path in (self.PATH, self.PATH.replace(".js", ".ts")):
            for body, name in (('add["constructor"]("return 1");', "constructor"), ('add["\\x63onstructor"]("return 1");', "constructor"),
                               ('add["\\u0063onstructor"]("return 1");', "constructor"), ('add["\\u{63}onstructor"]("return 1");', "constructor"),
                               ("add[`constructor`](\"return 1\");", "constructor"), ('expect(add)["toMatch\\u0053napshot"]();', "toMatchSnapshot"),
                               ('jest["set\\x4dock"](%s, {});' % self.STATE, "setMock"), ('add?.["req\\u0075ire"]("x");', "require")):
                with self.subTest(path=path, body=body):
                    self.assertIn('["%s"]' % name, gate(body, path)[1])
            # What names none of them is no refusal, with or without an escape; a template that is put together
            # when the file runs is not read, as a string that is.
            for body in ('const row = { "a\\tb": 1 };\n  expect(row["a\\tb"]).toBe(1);', "const row = {};\n  expect(row[`k${add(1, 2)}`]).toBe(undefined);",
                         'expect(add["\\u006eame"]).toBe("add");'):
                with self.subTest(path=path, body=body):
                    self.assertEqual(gate(body, path), [])
        self.assertEqual([design_static_es._unescaped(text) for text in ("a\\x41b", "\\u0041\\u{1F600}", "a\\nb\\\\c\\'d", "a\\\nb")],
                         ["aAb", "A\U0001F600", "a\nb\\c'd", "ab"])

    def test_every_call_the_rules_refuse_by_its_name_is_named_to_the_designer_of_either_file(self):
        # Jest's calls were named to the designer of Jest files alone and refused in a vitest file as well, where
        # such a name can only be a method of the project's own: its designer was refused for a rule it had not
        # read. They stand in the one list both designers read, and the rules refuse them as that list says.
        self.assertEqual(design_static_es.REFUSED_CALLS, design_static_es.FORBIDDEN_CALLS + design_static_es.JEST_CALLS
                         + design_static_es.SNAPSHOT_CALLS)
        for told in (leaf_test_design._designer_prompt(60, kind=ecosystems.NODE),
                     leaf_test_design._designer_prompt(60, kind=ecosystems.NODE, runner="jest")):
            for name in (*design_static_es.REFUSED_CALLS, *design_static_es.LOADING_CALLS, *design_static_es.FORBIDDEN_MEMBERS,
                         *design_static_es.FORBIDDEN_GLOBALS, *design_static_es.INLINE_SNAPSHOTS,
                         # And every mark by which a test is none that is sure to run: Jest's two were said to the
                         # designer of Jest files alone, and the rules hold them in either file.
                         *design_static_es.NOT_RUN, *design_static_es.NOT_SURE, *design_static_es.SKIPPED_SUITES):
                self.assertRegex(told, r"\b%s\b" % name)
            # Each said once, in the paragraph both designers read.
            self.assertEqual([told.count(word) for word in ("fails or failing", "inside xdescribe", "retryTimes")], [1, 1, 1])
        typed = self.PATH.replace(".js", ".ts")
        for text in ('test.failing("a", () => { expect(1).toBe(2); });\n',
                     'xdescribe("s", () => {\n  test("a", () => { expect(1).toBe(1); });\n});\n'):
            for path in (self.PATH, typed):
                self.assertEqual(design_static_es.static_reasons(text, frozenset(), path), ["no_test_function"])
        for path in (self.PATH, self.PATH.replace(".js", ".ts")):
            for name in design_static_es.REFUSED_CALLS:
                with self.subTest(path=path, name=name):
                    self.assertEqual(self.gate("client.%s(1);" % name, path=path), ["forbidden_call", "calls: client." + name])
                    self.assertEqual(self.gate("client.%s.call(client, 1);" % name, path=path)[0], "forbidden_call")
                    self.assertEqual(self.gate("const kept = client['%s'];" % name, path=path),
                                     ["forbidden_call", 'calls: ["%s"]' % name])
            # Under another name an import gives it, as the list says (the rule knew the first names of the list alone).
            self.assertEqual(self.gate('import { retryTimes as again } from %s;\nagain(3);' % self.STATE, path=path),
                             ["forbidden_call", "calls: again"])
            for call in ("requireActual", "requireMock"):  # a module named above, a name only a run knows, no plain call
                self.assertEqual(self.gate('const real = jest.%s("child_process");' % call, path=path),
                                 ["forbidden_import", "imports: child_process"])
                self.assertEqual(self.gate("const real = jest.%s(name);" % call, path=path),
                                 ["forbidden_import", "imports: a name only a run knows (line 1)"])
                self.assertEqual(self.gate("const real = jest.%s?.(%s);" % (call, self.STATE), path=path),
                                 ["forbidden_call", "calls: jest.%s?.()" % call])


class ScopeAuditTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for path, text in {
                "src/math.ts": "export const add = (a: number, b: number) => a + b;\n",
                "src/text/index.ts": "export const join = (a: string, b: string) => a + b;\n",
                "src/gone.ts": "export const gone = 1;\n",
                "tests/math.test.ts": 'import { describe, expect, test } from "vitest";\n'
                                      'import { add } from "../src/math.js";\nimport { join } from "../src/text";\n'
                                      'import type { Gone } from "../src/gone";\n'
                                      'describe("math", () => { test("adds", async () => {\n'
                                      '  const lazy = await import("../src/gone.js");\n  expect(add(1, 2)).toBe(3); }); });\n',
                "tests/gone.test.ts": 'import { expect, test } from "vitest";\nimport { gone } from "../src/gone";\n'
                                      'test("gone", () => { expect(gone).toBe(1); });\n',
                "tests/open.test.ts": 'import { gone } from "../src/gone";\nconst text = "never closed;\n'}.items():
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            (self.root / path).write_text(text)

    def plan(self, *checks):
        return {"selection": {"kept": ["math", "text"]}, "inventory": ["src/math.ts", "src/text/index.ts", "src/gone.ts"],
                "capabilities": [{"id": "math", "files": ["src/math.ts"]}, {"id": "text", "files": ["src/text/index.ts"]},
                                 {"id": "gone", "files": ["src/gone.ts"]}],
                "manifest": {"checks": [{"capabilities": ["math"], "argv": ["node", "run.mjs"], **check} for check in checks]}}

    def test_a_node_names_a_test_file_of_an_es_module_project(self):
        self.assertEqual([check_scope.node_source(node) for node in (
            "tests/math.test.ts", "tests/math.test.ts::math > adds", "src/a.spec.mjs", "tests/test_a.py::test_b")],
            ["tests/math.test.ts", "tests/math.test.ts", "src/a.spec.mjs", "tests/test_a.py"])
        for node in ("tests/types.d.ts", "tests/data.json", "../a.test.ts", "/a.test.ts", "a.test.rs"):
            with self.subTest(node=node):
                with self.assertRaises(ValueError):
                    check_scope.node_source(node)

    def test_the_audit_reads_what_a_test_file_imports(self):
        audit = check_scope.inspect_check_scope(self.root, self.plan(
            {"name": "math", "test_nodes": ["tests/math.test.ts::math > adds"]}))
        self.assertEqual((audit["status"], audit["issues"]), ("ready", []))
        found = {item["module"]: (item["paths"], item["capabilities"], item["conditional"], item["retired_capabilities"])
                 for item in audit["checks"][0]["imports"]}
        self.assertEqual(found, {
            "vitest": ([], [], False, []), "../src/math.js": (["src/math.ts"], ["math"], False, []),
            "../src/text": (["src/text/index.ts"], ["text"], False, []),
            # A type and an import that loads when its line runs are evidence for a review, no demand.
            "../src/gone": (["src/gone.ts"], ["gone"], True, ["gone"]),
            "../src/gone.js": (["src/gone.ts"], ["gone"], True, ["gone"])})
        self.assertEqual(audit["checks"][0]["status"], "inspected")

    def test_a_test_of_retired_source_alone_is_an_issue_as_for_python(self):
        audit = check_scope.inspect_check_scope(self.root, self.plan({"name": "gone", "test_nodes": ["tests/gone.test.ts"]}))
        self.assertEqual(audit["status"], "needs_review")
        self.assertEqual([(issue["code"], issue["capabilities"], issue["paths"]) for issue in audit["issues"]],
                         [("check_scope_mapping_incomplete", ["gone"], ["tests/gone.test.ts"])])

    def test_a_node_the_file_does_not_hold_and_a_file_that_does_not_close_are_invalid(self):
        for node, said in (("tests/math.test.ts::math > subtracts", "not statically defined"),
                           ("tests/open.test.ts", "does not close")):
            with self.subTest(node=node):
                audit = check_scope.inspect_check_scope(self.root, self.plan({"name": "bad", "test_nodes": [node]}))
                self.assertEqual([issue["code"] for issue in audit["issues"]], ["check_scope_invalid"])
                self.assertIn(said, audit["issues"][0]["detail"])
        for node in ("tests/math.test.ts::math", "tests/math.test.ts::adds"):  # a suite, and a test by its own name
            with self.subTest(node=node):
                audit = check_scope.inspect_check_scope(self.root, self.plan({"name": "good", "test_nodes": [node]}))
                self.assertEqual(audit["issues"], [])

    def test_the_test_files_a_command_names_are_its_nodes(self):
        audit = check_scope.inspect_check_scope(self.root, self.plan(
            {"name": "named", "argv": ["node", "node_modules/vitest/vitest.mjs", "run", "tests/math.test.ts", "src/math.ts",
                                       "tests/missing.test.ts", "--reporter=junit"]},
            {"name": "bare", "argv": ["npm", "test"]}))
        self.assertEqual([(check["test_nodes"], check["status"]) for check in audit["checks"]],
                         [(["tests/math.test.ts"], "inspected"), ([], "not_inspected")])


if __name__ == "__main__":
    unittest.main()
