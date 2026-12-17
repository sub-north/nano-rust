# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reader of ES modules: what it reads of imports, exports and functions, and what it says it could not read."""
import unittest
import unittest.mock

from nanolize import es_modules


def imports(text, path="a.ts"):
    return [(item["specifier"], item["form"], item["type_only"]) for item in es_modules.read(text, path)["imports"]]


def exports(text, path="a.ts"):
    return [(item["name"], item["local"], item["kind"], item["type_only"], item["from"])
            for item in es_modules.read(text, path)["exports"]]


def functions(text, path="a.ts"):
    return {item["qualified"]: (item["kind"], item["body"], None if item["body_start"] is None
                                else text[item["body_start"]:item["body_end"]])
            for item in es_modules.read(text, path)["functions"]}


def undecided(text, path="a.ts"):
    return [item["what"] for item in es_modules.read(text, path)["undecided"]]


class SkippedTextTests(unittest.TestCase):
    def test_what_strings_templates_comments_and_regular_expressions_hold_is_not_read(self):
        text = "\n".join([
            "#!/usr/bin/env node",
            "// import a from 'comment';",
            "/* export function hidden() {}",
            "   import b from 'block'; */",
            "const text = \"import c from 'string'\" + 'export const d = 1';",
            "const made = `import e from 'template' ${ `nested ${ '}' } \\` ` } export default 1`;",
            "const found = /[\"'`/{]\\/import f from/g.test(text), half = 8 / 4 / 2;",
            "const last = text.replace(/'/g, \"export const g = 1\");",
            "import real from './real';",
        ])
        record = es_modules.read(text, "a.ts")
        self.assertEqual((record["complete"], record["undecided"], record["exports"], record["functions"]), (True, [], [], []))
        self.assertEqual(imports(text), [("./real", "static", False)])

    def test_a_division_is_no_regular_expression(self):
        # Read as a regular expression, each pair of slashes would hold the import between them.
        text = "const a = (b + c) / 2; import g from './g'; const d = e / f; const h = i++ / 2; import k from './k'; " \
               "const m = n[0] / o; const p = 4 / 2; import q from './q'; const r = 1 / s;"
        self.assertEqual(imports(text), [("./g", "static", False), ("./k", "static", False), ("./q", "static", False)])
        self.assertTrue(es_modules.read(text)["complete"])

    def test_what_never_closes_is_said_and_what_stands_before_it_is_kept(self):
        for text, what in (("import a from './a';\nconst b = 'never closed;\nexport const c = 1;\n", "unterminated"),
                           ("import a from './a';\nconst b = `never ${ closed;\n", "unterminated"),
                           ("import a from './a';\n/* never closed\nexport const c = 1;\n", "unterminated"),
                           ("import a from './a';\nfunction b() { if (c) {\n}\n", "unbalanced")):
            with self.subTest(text=text):
                record = es_modules.read(text, "a.ts")
                self.assertFalse(record["complete"])
                self.assertEqual([item["what"] for item in record["undecided"]], [what])
                self.assertEqual(record["undecided"][0]["line"], 2)
                self.assertEqual([item["specifier"] for item in record["imports"]], ["./a"])

    def test_an_element_is_skipped_where_a_file_may_hold_one(self):
        text = "\n".join([
            "import React from 'react';",
            "export const View = ({ items }: Props) => {",
            "  const pick = <T,>(value: T) => value;",
            "  return (",
            "    <ul className=\"it's\" onClick={() => { void import('./clicked'); }}>",
            "      {items.map((item) => <li key={item.id}>Don't stop: {item.name} </li>)}",
            "      <></>",
            "      <br />",
            "    </ul>",
            "  );",
            "};",
            "export function after() { return 1 < 2; }",
        ])
        record = es_modules.read(text, "view.tsx")
        self.assertEqual((record["complete"], record["undecided"]), (True, []))
        self.assertEqual([item["qualified"] for item in record["functions"]], ["View", "View::pick", "after"])
        self.assertEqual(imports(text, "view.tsx"), [("react", "static", False), ("./clicked", "dynamic", False)])
        # In a file that holds no elements the same sign opens the type parameters of an arrow.
        plain = "export const pick = <T>(value: T): T => value;\nexport const less = a < b;\n"
        self.assertEqual(functions(plain, "pick.ts"), {"pick": ("function", "expression", "value")})


class TypeParameterTests(unittest.TestCase):
    """``<`` where a value starts opens an element or the type parameters of a function type: both begin alike."""

    def kinds(self, text, path="a.js"):
        module = es_modules._Module(text, path)
        return [token[0] for token in module.tokens].count("jsx"), len(module.aside)

    def test_type_parameters_before_a_parameter_list_are_no_element(self):
        # Before: each of these was read as an element that never closes, and nothing of the file after it
        # was read (complete False). They are the forms of a Flow file and of a .tsx file.
        for line in ("export const first: <T>(value: T) => T = choose;",
                     "type Dispatcher = {\n  use: <T>(Usable<T>) => T,\n  read<T>(context: Context<T>): T,\n};",
                     "function refresh(): <T>(?() => T, ?T) => void {\n  return run;\n}",
                     "export type Callback = <A>(\n  id: any,\n  args: Promise<A>,\n) => void;",
                     "declare class Process {\n  nextTick: <T>(cb: (...T) => mixed, ...T) => void;\n}",
                     "const bound: <T: {+current: mixed}, U = T>(ref: T) => U = run;",
                     "const made = <T>(value: T): T => value;", "const made = async <T>(value: T): Promise<T> => value;"):
            for path in ("a.js", "a.tsx"):
                with self.subTest(line=line, path=path):
                    text = line + "\nexport function after(): void {\n  run();\n}\n"
                    record = es_modules.read(text, path)
                    self.assertTrue(record["complete"], record["undecided"])
                    self.assertIn("after", functions(text, path))
                    self.assertEqual(self.kinds(text, path), (0, 0))  # no element, and nothing kept aside for one
        self.assertEqual(functions("export const first: <T>(value: T) => T = (value) => {\n  return value;\n};\n", "a.js"),
                         {"first": ("function", "block", "{\n  return value;\n}")})

    def test_such_a_reading_that_closes_on_another_tag_was_none_either(self):
        # Before: the reading as an element went on to the first closing tag it met, whatever its name, so
        # the code between was an element's text: the file was complete and a function of it was missing.
        text = ("export const first: <T>(value: T) => T = choose;\nexport function hidden() {\n  return 1;\n}\n"
                "// a note that holds a closing tag: </b>\nexport function after() {\n  return 2;\n}\n")
        self.assertEqual(sorted(functions(text, "a.js")), ["after", "hidden"])
        self.assertTrue(es_modules.read(text, "a.js")["complete"])

    def test_an_element_is_one_as_before(self):
        # What closes on its own name is an element, also where it begins as type parameters do; and an
        # element that does not close is not read as code.
        for text, elements in (("const view = <T>(one)</T>;\n", 1), ("const view = <div>(one)</div>;\n", 1),
                               ("const view = <List<Item> items={all}>(none)</List>;\n", 1),
                               ("const view = <>\n  <a.b c='d'>{one}</a.b>\n</>;\n", 1)):
            with self.subTest(text=text):
                record = es_modules.read(text + "export function after() {}\n", "a.tsx")
                self.assertTrue(record["complete"])
                self.assertEqual(self.kinds(text, "a.tsx")[0], elements)
        for text in ("const view = <div className='x'>\n  text\n", "const view = <Trans>\n  text here\n",
                     "const view = <T>(one);\nconst open = 'never closed\n"):
            with self.subTest(text=text):
                self.assertFalse(es_modules.read(text, "a.jsx")["complete"])
        # In a file that holds no element the bracket is a bracket, as it always was.
        self.assertEqual(self.kinds("const made = <T>(value: T): T => value;\n", "a.ts"), (0, 0))

    def test_the_work_does_not_double_with_each_level_of_such_brackets(self):
        # Before: a reading as an element that failed was followed by a reading of the same text as code, in
        # which every ``<`` further in was read as an element again: each level doubled the readings, and a
        # file of 400 bytes took minutes.
        def readings(text, path="a.js"):
            lexer = es_modules._Lexer(text, True)
            tokens, stopped = lexer.tokens()
            self.assertIsNone(stopped)
            return lexer.readings
        value = annotation = "1"
        for _ in range(40):
            value, annotation = "g(<T>(a: T) => {%s})" % value, "<T>(a: {f: %s}) => T" % annotation
        # No tag of that name closes after it: nothing is read as an element at all.
        self.assertEqual(readings("const v = %s;\nexport function after() {}\n" % value), 0)
        self.assertEqual(readings("const v: %s = run;\nexport function after() {}\n" % annotation), 0)
        self.assertEqual(readings("type D = {\n" + "  use: <T>(value: Array<T>) => T,\n" * 300 + "};\n"), 0)
        # Where one does (here in a comment at the end), each place is read once, whatever stands around it.
        for depth in (6, 12):
            nested = "1"
            for _ in range(depth):
                nested = "g(<T>(a: T) => {%s})" % nested
            with self.subTest(depth=depth):
                self.assertLessEqual(readings("const v = %s;\n// a closing tag: </T>\n" % nested), depth)
        text = "const v: %s = run;\nexport function after() {}\n" % annotation
        self.assertIn("after", functions(text, "a.js"))
        # An element that stands in such a text is read once too, and what its braces hold is kept: the import
        # in it is one of the file's, though the first reading of the text around it was given up.
        text = ("const pick = <T>(value: T) => { return <b>{import('./lazy')}</b>; };\n"
                "// two closing tags: </x> and </T>\nexport function after() {}\n")
        self.assertEqual(imports(text, "a.js"), [("./lazy", "dynamic", False)])
        self.assertEqual(sorted(functions(text, "a.js")), ["after", "pick"])
        self.assertEqual(readings(text), 2)  # the text around it once, the element once

    def test_an_element_that_is_the_value_of_an_attribute(self):
        # Before: its ``/>`` ended the tag it stands in, and the closing tag of that one closed the element
        # around it; with the check of a closing tag's name the element around it was then taken for type
        # parameters, and a file that had been read to its end was not.
        text = "\n".join([
            "function View() {",
            "  return <p>(<Box icon=<Icon /> label = <b>one</b>>{import('./lazy')}</Box>)</p>;",
            "}",
            "export function after() { return 1 }",
            "import last from 'last';",
        ])
        record = es_modules.read(text, "a.jsx")
        self.assertEqual((record["complete"], record["undecided"]), (True, []))
        self.assertEqual(sorted(imports(text, "a.jsx")), [("./lazy", "dynamic", False), ("last", "static", False)])
        self.assertEqual({name: found[1] for name, found in functions(text, "a.jsx").items()}, {"View": "block", "after": "block"})
        self.assertEqual(self.kinds(text, "a.jsx")[0], 1)  # one element, to its own closing tag
        # A ``<`` after a name in a tag opens type arguments, as before.
        self.assertTrue(es_modules.read("const view = <List<Item> items={all}>(none)</List>;\n", "a.tsx")["complete"])

    def test_a_bound_that_is_an_object_type_with_semicolons(self):
        text = "const pick = <T: {a: number; b: string}>(value: T) => value;\nexport function after() {}\n"
        self.assertEqual(sorted(functions(text, "a.js")), ["after", "pick"])
        # A statement's end before the parameters close says that they are none.
        self.assertFalse(es_modules.read("const view = <T>one; </T>two</T>;\nconst open = <T: a; b>(c)\n", "a.js")["complete"])

    def test_a_comment_among_the_attributes_of_an_element_is_no_attribute(self):
        # Before: an apostrophe in such a comment opened a string, which ended at the next one or never,
        # and a ``/>`` or a ``>`` in it ended the tag there.
        text = "\n".join([
            "export function View() {",
            "  return (",
            "    <Editor",
            "      // the tag does not close with /> here, and it's no string",
            "      value={source}",
            "      /* one more: <b> and /> and 'half */",
            "      onChange={(next) => import('./later')}",
            "    />",
            "  );",
            "}",
            "export function after() {}",
        ])
        record = es_modules.read(text, "a.jsx")
        self.assertTrue(record["complete"], record["undecided"])
        self.assertEqual(sorted(functions(text, "a.jsx")), ["View", "after"])
        self.assertEqual([(item["specifier"], item["form"]) for item in record["imports"]], [("./later", "dynamic")])
        # The words of a comment and the names of attributes are no names of the code.
        self.assertFalse({"here", "half", "value", "onChange"} & set(es_modules.names(text, "a.jsx")))


CALL = '(held = require("a" + "b"))'


class ValueOrNameTests(unittest.TestCase):
    """Where a slash divides and a ``<`` compares: behind what ends a value. A text read the other way hides
    what stands between the slashes, or between the tags, in a token that is not read, or reads code as the
    text of a string. Where what stands around does not say which it is, the text is not read to its end."""

    def kinds(self, text, path="a.jsx"):
        module = es_modules._Module(text, path)
        return module.record["complete"], [token[0] for token in module.tokens if token[0] in ("regex", "jsx")]

    def read(self, text, path):
        record = es_modules.read(text + "\n", path)
        return (record["complete"], [(item["form"], item["specifier"]) for item in record["imports"]],
                es_modules.two_ways(text + "\n", path))

    def test_a_division_behind_a_name_is_read_as_code(self):
        # Before: behind every word after which a value starts, a slash opened a regular expression and a
        # ``<`` an element. Such a word may be a member's name, and three of them may be names of their own
        # (``of``, ``yield``, ``await``). ``var of = 1; x = of / (held = require(s)) / 1`` is two divisions
        # that Node runs; it was read as one regular expression, in a file read to its end, and the call in it
        # was in no token: no import, no call, no name. The same behind a closing brace and a closing bracket,
        # which were always taken for the end of a value: behind a statement's block and behind the bracket of
        # an ``if`` a regular expression begins, and its quote was read as the start of a string.
        for text in ("var x = table.return / %s / 1;", "var x = table.return <a> %s </a>/.source.length;",
                     "var x = table?.of / %s / 1;",
                     "var of = 1; var x = of / %s / 1;", "var of = 1; var x = of <a> %s </a>/.source.length;",
                     "var of = 1; for (var i = of / %s / 1; i < 1; i++) {}", "var of = 1; for (;of / %s / 1 < 0;) {}",
                     "var yield = 1; var x = yield / %s / 1;", "var yield = 1; var x = yield <a> %s </a>/.source.length;",
                     # ``yield`` is a name in every function that is written without a star, and in an arrow
                     # without a block of its own inside one that is written with it; ``await`` likewise in a
                     # function that is not async.
                     "var yield = 1; function f() { return yield / %s / 1; }",
                     "var yield = 1; function* g() { var f = () => yield / %s / 1; }",
                     "var yield = 1; function* g() { run(() => (1, yield <a> %s </a>/.source.length)); }",
                     "var yield = 1; function* g() { var f = () => { return yield / %s / 1; }; }",
                     "var yield = 1; function* g() { function f() { return yield / %s / 1; } }",
                     "var await = 1; function f() { return await / %s / 1; }",
                     "var await = 1; async function f() { const g = () => await / %s / 1; }",
                     "var await = 1; const f = (x) => await <a> %s </a>/.source.length;",
                     "var yield = 1; const f = async () => yield / %s / 1;",
                     "var yield = 1; var f = function ()\n{ return yield / %s / 1; };",
                     "var await = 1, async = 2;\nasync\nfunction f() { return await / %s / 1; }",
                     "var of = 1, x\nof / %s / 1;",
                     # Where they are the words, a regular expression follows, and what stands behind it is code.
                     "async function f() { return await /a/ / %s / 2; }", "async function f() { await /'/, %s, /'/; }",
                     "const f = async () => { await /'/, %s, /'/; };", "const f = async (x) => (await /'/, %s, /'/);",
                     "function* g() { yield /'/, %s, /'/; }", "const o = {async *all() { yield /'/, %s, await /'/; }};",
                     "for (const m of /'/.exec(s)) { run(%s, /'/); }",
                     # An arrow without a block of its own ends at a comma; an object where a value stands is passed.
                     "function* g() { run(() => 1, yield /'/, %s, /'/); }",
                     "function* g() { return typeof {a: yield /'/, b: %s, c: /'/}; }",
                     # Behind the bracket of an ``if`` or a loop, behind a statement's block and behind a function
                     # that is a statement, a statement begins: a regular expression, a negation.
                     "if (ready) /'/.test(s), %s, /'/.test(s);", "while (more) !/'/.test(s), %s, /'/.test(s);",
                     "if (ready) {} /'/.test(s), %s, /'/.test(s);", "try {} finally {} !/'/.test(s), %s, /'/.test(s);",
                     "function f() {}\n/'/.test(s), %s, /'/.test(s);",
                     "var x = 1; {} /'/.test(s), %s, /'/.test(s);", "if (ready) {} {} /'/.test(s), %s, /'/.test(s);",
                     # Behind a value: an object, a call, a name, TypeScript's ``value!``.
                     "var x = {} / %s / 1;", "var x = run(1) / %s / 1;", "var x = [1] / %s / 1;",
                     "var x = y! / %s / 1;", "var x = (y)! / %s / 1;", "var x = table.return! / %s / 1;"):
            for path in ("a.js", "a.ts", "a.tsx"):
                with self.subTest(text=text, path=path):
                    self.assertEqual(self.read(text % CALL, path), (True, [("require", None)], None))
                    self.assertIn("held", es_modules.names(text % CALL + "\n", path))

    def test_where_it_is_not_told_the_text_is_not_read_to_its_end(self):
        # Before (the first fix): ``await`` was taken for a name wherever it stood, so ``await /'/, code, /'/``
        # was a division by a string that held the code, in a file read to its end. Whether ``await`` is the
        # word at the top of a text depends on whether the text is a module, which no token says; and so it is
        # with a brace that is not known. Not read is the safe answer: hidden is not.
        for text in ("await /'/, %s, /'/;", "var await = 1; var x = await / %s / 1;",
                     "var await = 1; var x = await <a> %s </a>/.source.length;", "var await = 1; var x = await! / %s / 1;",
                     # A function that is written with the type it returns, and an arrow written so.
                     "function* g(): Gen { yield /'/, %s, /'/; }", "function* g(): A | {size: number} { yield /'/, %s, /'/; }",
                     "var yield = 1; function* g() { function f(): number { return yield / %s / 1; } }",
                     "const f = async (x): Promise<void> => await /'/, %s, /'/;",
                     "const f = async (x): Result => await /'/, %s, /'/;", "const f = async (x): (Result) => await /'/, %s, /'/;",
                     # A brace behind ``return`` on the next line is a block, behind it on its line a value.
                     "function f() { return\n{} /'/.test(s), %s, /'/.test(s); }",
                     # What only looks like a function with a star: a member called so, a product before a block.
                     "var yield = 1; var x = table.function * (3)\n{ x = yield / %s / 1; }",
                     "var yield = 1; var x = a * b(3)\n{ x = yield / %s / 1; }",
                     # A brace that may end a value or a statement: a function that is none of its own, a class.
                     "var x = function () {} / %s / 1;", "class A {} /'/.test(s), %s, /'/.test(s);",
                     "label: {} /'/.test(s), %s, /'/.test(s);",
                     # A condition's colon: where the arrow before it ends is not told.
                     "var yield = 1; function* g() { return c ? () => 1 : yield / %s / 1; }",
                     "var of = 1; for (const x of of / %s / 1) {}"):
            for path in ("a.js", "a.tsx"):
                with self.subTest(text=text, path=path):
                    complete, _, line = self.read(text % CALL, path)
                    self.assertEqual((complete, line is not None), (False, True))
        # Before (the second fix): a brace behind ``void`` was an object, as behind every word a value follows.
        # ``f(): void {`` is a function's body: its closing brace ended a value, the slash behind it divided,
        # and the code stood in a string, in a file read to its end.
        # And so with ``keyof`` before the braces of a type: the line's end closes the type, the next line is code.
        for text in ("function f(): void {}\n/'/, %s, /'/;", "// @flow\nfunction f(): void {}\n/'/, %s, /'/;",
                     "class A {\n  m(): void {}\n  n(): void {} /'/, %s, /'/;\n}", "type K = keyof {a: 1}\n/'/, %s, /'/;"):
            for path in ("a.js", "a.ts"):
                with self.subTest(text=text, path=path):
                    complete, _, line = self.read(text % CALL, path)
                    self.assertEqual((complete, line is not None), (False, True))
        # A text that has such a function and nothing behind its brace that could be read two ways is read whole.
        for text in ("import x from './x';\nexport function f(): void { g(1 / 2); }\nexport const a = f() / 2;",
                     "import x from './x';\nclass A {\n  m(): void { this.n = 1 / 2; }\n  n(): void {}\n}\nexport default A;",
                     "import x from './x';\nconst u = void 0, v = void {};"):
            with self.subTest(text=text):
                self.assertEqual(self.read(text, "a.ts"), (True, [("static", "./x")], None))
        # Where no regular expression and no element could be read there, both readings are one.
        self.assertEqual(self.read("var await = 1; var x = await / 2;\nvar y = await < x;", "a.js"), (True, [], None))
        self.assertIsNone(es_modules.two_ways("export const open = 'never closed\n", "a.js"))  # another reason

    def test_a_regular_expression_and_an_element_behind_a_word_of_the_language_stay_what_they_are(self):
        generator = ("async function* View(list) {\n  yield <span key=\"1\">Who (is) it's</span>;\n"
                     "  for (const item of list) {\n    if (item) {\n      try {\n        yield <li>{item}</li>;\n"
                     "      } finally {\n        yield <hr/>;\n      }\n    } else {\n      yield <br/>\n    }\n  }\n"
                     "  switch (list.length) {\n    case 0:\n      yield <i/>;\n  }\n"
                     "  for await (const one of list) {\n    yield <w/>;\n  }\n  do {\n    yield <d/>;\n  } while (more);\n"
                     "  {\n    yield <p/>;\n  }\n"
                     "  const double = (x) => x * 2;\n  yield <a/>;\n  const same = (x) => x\n  yield <b/>;\n"
                     "  const first = yield <u/>;\n  run(yield <s/>, [yield <q/>], {held: yield <o/>});\n  yield /a+/;\n"
                     "  const text = await /b/.exec(yield <e/>);\n}\n")
        for text, found in ((generator, ["jsx"] * 14 + ["regex", "regex", "jsx"]),
                            ("class A {\n  *all() {\n    yield <a/>;\n  }\n  async *[Symbol.asyncIterator]() {\n    yield <b/>;\n  }\n"
                             "  static *'named'() {\n    yield <c/>;\n  }\n}\n", ["jsx"] * 3),
                            ("const all = function* () {\n  yield <a/>;\n};\nconst more = {\n  *each() {\n    yield <b/>;\n  },\n};\n",
                             ["jsx"] * 2),
                            ("export default async function () {\n  return await /a/.test(s);\n}\n"
                             "const f = async (x) => await /b/.test(x);\nconst g = async x => {\n  await /c/.test(x);\n};\n"
                             "class A {\n  async run() {\n    await /d/.test(s);\n  }\n}\n", ["regex"] * 4),
                            ("function f(s) {\n  return /a+/.test(s) ? typeof /b/ : void /c/;\n}\n", ["regex"] * 3),
                            ("for (const m of /a(b)/g[Symbol.matchAll](s)) {\n  use(m);\n}\n", ["regex"]),
                            ("for await (const [m] of /a/g.all(s)) {\n  use(m);\n}\n", ["regex"]),
                            ("for (const {a} of <List/>.items) {\n  use(a);\n}\n", ["jsx"]),
                            ("if (ready) !/a/.test(s) && run();\nwhile (more) !/b/.test(s);\nif (ready) /c/.test(s) && run();\n",
                             ["regex"] * 3),
                            ("if (ready) {\n  run();\n}\n/a/.test(s) && run();\nfunction f() {}\n/b/.test(s);\n", ["regex"] * 2),
                            ("const no = !/a/.test(s);\nconst b = x && !/b/.test(s);\nconst c = [!/c/];\n", ["regex"] * 3),
                            ("const x = a.length / 2 / b;\nconst y = (a) / 2 / c;\nconst z = t.in / 2 / d;\nconst w = a! / 2 / b;\n"
                             "const v = {a: 1}.a / 2 / c;\nconst u = run(a)[0] / 2 / d;\n", []),
                            ("const v = <a href=\"x\">it's</a>;\nconst w = cond ? <b/> : <c/>;\nconst u = list.map((x) => <d/>);\n",
                             ["jsx"] * 4)):
            with self.subTest(text=text):
                self.assertEqual(self.kinds(text), (True, found))


class FlowTests(unittest.TestCase):
    """The statements and the types of Flow that have no other reading."""

    def test_an_opaque_type_is_a_type_alias(self):
        # Before: ``export opaque type`` was an export of a form not known (undecided), and exported nothing.
        text = ("export opaque type Id: string = string;\nexport opaque type Box<T> = {value: T};\n"
                "opaque type Local = number;\ndeclare opaque type Hidden;\ndeclare export opaque type Shown;\n")
        self.assertEqual(exports(text, "a.js"), [("Id", "Id", "type_alias", True, None), ("Box", "Box", "type_alias", True, None),
                                                 ("Shown", "Shown", "type_alias", True, None)])
        self.assertEqual(undecided(text, "a.js"), [])
        # A name ``opaque`` before something else is a name.
        self.assertEqual(exports("const opaque = 1;\nexport const type = opaque;\n", "a.js"),
                         [("type", "type", "constant", False, None)])

    def test_an_import_of_a_type_of_a_value_loads_nothing(self):
        # Before: ``import typeof Name`` was undecided and no import at all, and ``import typeof * as`` and
        # ``import typeof {names}`` were a default import named typeof beside imports of values.
        text = ("import typeof Renderer from 'renderer';\nimport typeof * as All from './all';\n"
                "import typeof {a, b as c} from './named';\nimport {typeof d, type E, f} from './mixed';\n")
        record = es_modules.read(text, "a.js")
        self.assertEqual([(item["specifier"], item["type_only"], [(name["name"], name["as"], name["type_only"])
                                                                  for name in item["names"]]) for item in record["imports"]],
                         [("renderer", True, [("default", "Renderer", True)]), ("./all", True, [("*", "All", True)]),
                          ("./named", True, [("a", "a", True), ("b", "c", True)]),
                          ("./mixed", False, [("d", "d", True), ("E", "E", True), ("f", "f", False)])])
        self.assertEqual(record["undecided"], [])

    def test_a_maybe_type_and_the_type_of_a_component_are_types(self):
        # Before: a return type that begins with ``?``, or is ``component(...)``, ended where it began, so the
        # function was read as one without a body: no knockout could replace it.
        text = "\n".join([
            "export function find(key: ?Key, ...rest: Array<mixed>): ?{value: number} {",
            "  return null;",
            "}",
            "export const later: ?(() => void) = () => {",
            "  run();",
            "};",
            "class Store {",
            "  get(key: Key): ?Value {",
            "    return this.all[key];",
            "  }",
            "}",
            "export function wrap(Inner: component(...props: any)): component(...props: any) renders Inner {",
            "  return Inner;",
            "}",
        ])
        self.assertEqual({name: found[:2] for name, found in functions(text, "a.js").items()},
                         {"find": ("function", "block"), "later": ("function", "block"), "Store::get": ("method", "block"),
                          "wrap": ("function", "block")})
        # A name ``component`` that is no such type is a name.
        self.assertEqual({name: found[1] for name, found in functions(
            "const component = (x) => x;\nfunction plain(): component {\n  return made;\n}\n", "a.ts").items()},
            {"component": "expression", "plain": "block"})


class ImportTests(unittest.TestCase):
    def test_the_forms_of_an_import(self):
        text = "\n".join([
            "import whole, { one as other, type Kind, two } from './named.js';",
            "import * as space from 'package';",
            "import './effect';",
            "import type { Shape } from './shapes';",
            "import { type A, type B } from './both';",
            "import type from './a-default-named-type';",
            "import fs = require('fs');",
            "const old = require('./old');",
            "const lazy = () => import('./lazy');",
            "const tagged = `${ require('./inside') }`;",
            "let known: typeof import('./known');",
            "type Loaded = import('./loaded').Loaded;",
            "const meta = import.meta.url, own = this.import('./method'), other = loader.require('./method');",
        ])
        self.assertEqual(imports(text), [
            ("./named.js", "static", False), ("package", "static", False), ("./effect", "side_effect", False),
            ("./shapes", "static", True), ("./both", "static", True), ("./a-default-named-type", "static", False),
            ("fs", "require", False), ("./old", "require", False), ("./lazy", "dynamic", False),
            ("./inside", "require", False), ("./known", "dynamic", True), ("./loaded", "dynamic", True)])
        first = es_modules.read(text, "a.ts")["imports"][0]
        self.assertEqual(first["names"], [{"name": "default", "as": "whole", "type_only": False},
                                          {"name": "one", "as": "other", "type_only": False},
                                          {"name": "Kind", "as": "Kind", "type_only": True},
                                          {"name": "two", "as": "two", "type_only": False}])
        self.assertEqual((first["line"], first["column"]), (1, 0))
        self.assertEqual(es_modules.read(text, "a.ts")["imports"][1]["names"], [{"name": "*", "as": "space", "type_only": False}])
        self.assertEqual(undecided(text), [])

    def test_an_import_says_where_its_statement_or_its_call_begins_and_ends(self):
        text = "\n".join([
            'import a, { b } from "./a.js";',
            "import './effect'",
            'import data from "./data.json" with { type: "json" };',
            'export { c } from "./c"; export * from "./d"',
            'import fs = require("fs");',
            'const lazy = await import("./lazy.js"), old = require("./old");',
            "const inner = `${ require('./inner') }`;",
        ])
        spans = [(item["specifier"], None if item["end"] is None else text[item["start"]:item["end"]])
                 for item in es_modules.read(text, "a.ts")["imports"]]
        self.assertEqual(spans, [
            ("./a.js", 'import a, { b } from "./a.js";'), ("./effect", "import './effect'"),
            ("./data.json", 'import data from "./data.json" with { type: "json" };'),
            ("./c", 'export { c } from "./c";'), ("./d", 'export * from "./d"'), ("fs", 'import fs = require("fs");'),
            ("./lazy.js", 'import("./lazy.js")'), ("./old", 'require("./old")'),
            ("./inner", None)])  # in a template's substitution: no statement stands there
        # What is left when each statement is taken out, from the last to the first, is the rest of the text.
        left = text
        for item in reversed([item for item in es_modules.read(text, "a.ts")["imports"] if item["form"] in ("static", "side_effect")]):
            left = left[:item["start"]] + left[item["end"]:]
        self.assertEqual(left.split("\n")[:3], ["", "", ""])

    def test_an_import_of_a_name_only_a_run_knows_is_undecided_and_not_absent(self):
        text = "const a = await import(name);\nconst b = require(`./${name}`);\nconst c = require('./' + name);\n"
        self.assertEqual(imports(text), [(None, "dynamic", False), (None, "require", False), (None, "require", False)])
        self.assertEqual(undecided(text), ["specifier"] * 3)


class ExportTests(unittest.TestCase):
    def test_the_declarations_a_module_exports(self):
        text = "\n".join([
            "export function plain() {}",
            "export async function* made() {}",
            "export class Thing {}",
            "export abstract class Base {}",
            "export const fixed = 1, bound = () => 1;",
            "export let open = 2;",
            "export var old = 3;",
            "export enum Color { Red }",
            "export const enum Fast { A }",
            "export declare const given: string;",
            "export type Alias = { a: 1 };",
            "export interface Shape { area(): number }",
            "export namespace Space { export function inside() {} }",
            "export const { first, second: renamed, ...others } = source, [head] = list;",
        ])
        self.assertEqual(exports(text), [
            ("plain", "plain", "function", False, None), ("made", "made", "function", False, None),
            ("Thing", "Thing", "class", False, None), ("Base", "Base", "class", False, None),
            ("fixed", "fixed", "constant", False, None), ("bound", "bound", "function", False, None),
            ("open", "open", "variable", False, None), ("old", "old", "variable", False, None),
            ("Color", "Color", "enum", False, None), ("Fast", "Fast", "enum", False, None),
            ("given", "given", "constant", False, None), ("Alias", "Alias", "type_alias", True, None),
            ("Shape", "Shape", "interface", True, None), ("Space", "Space", "namespace", False, None),
            ("first", "first", "constant", False, None), ("renamed", "renamed", "constant", False, None),
            ("others", "others", "constant", False, None), ("head", "head", "constant", False, None)])
        self.assertEqual(undecided(text), [])

    def test_lists_renames_and_re_exports(self):
        text = "\n".join([
            "function local() {}",
            "const value = 1;",
            "type Kind = string;",
            "import { taken } from './taken';",
            "export { local, value as renamed, type Kind, taken };",
            "export { one as other, default as whole } from './source.js';",
            "export * from './all';",
            "export * as space from './space';",
            "export type { Only } from './types';",
            "export type * from './every-type';",
        ])
        self.assertEqual(exports(text), [
            ("local", "local", "function", False, None), ("renamed", "value", "constant", False, None),
            ("Kind", "Kind", "type_alias", True, None), ("taken", "taken", "name", False, None),
            ("other", "one", "reexport", False, "./source.js"), ("whole", "default", "reexport", False, "./source.js"),
            ("*", "*", "reexport", False, "./all"), ("space", "*", "reexport", False, "./space"),
            ("Only", "Only", "reexport", True, "./types"), ("*", "*", "reexport", True, "./every-type")])
        # A re-export is an import of its module as well: the file needs it.
        self.assertEqual(imports(text)[1:], [("./source.js", "reexport", False), ("./all", "reexport", False),
                                              ("./space", "reexport", False), ("./types", "reexport", True),
                                              ("./every-type", "reexport", True)])
        # A function an export list names is exported, as one that says so itself.
        self.assertTrue(es_modules.read(text, "a.ts")["functions"][0]["exported"])

    def test_the_forms_of_a_default_export(self):
        for text, expected in (("export default function named() {}", ("default", "named", "function", False, None)),
                               ("export default async function () {}", ("default", None, "function", False, None)),
                               ("export default class Thing {}", ("default", "Thing", "class", False, None)),
                               ("export default class {}", ("default", None, "class", False, None)),
                               ("const value = 1;\nexport default value;", ("default", "value", "constant", False, None)),
                               ("export default (a) => a + 1;", ("default", None, "function", False, None)),
                               ("export default { a: 1 };", ("default", None, "expression", False, None)),
                               ("export default interface Shape {}", ("default", "Shape", "interface", True, None))):
            with self.subTest(text=text):
                self.assertEqual(exports(text), [expected])
        self.assertEqual(functions("export default async function () { return 1; }"),
                         {"default": ("function", "block", "{ return 1; }")})
        self.assertEqual(functions("export default (a) => a + 1;"), {"default": ("function", "expression", "a + 1")})

    def test_the_signatures_of_an_overloaded_function_are_one_export(self):
        text = "export function over(a: string): string;\nexport function over(a: number): number;\n" \
               "export function over(a: any): any { return a; }\n"
        self.assertEqual(exports(text), [("over", "over", "function", False, None)])
        self.assertEqual([item["body"] for item in es_modules.read(text)["functions"]], ["overload", "overload", "block"])

    def test_what_an_export_does_not_say_plainly_is_undecided(self):
        self.assertEqual(undecided("export const { a: { b } } = c;"), ["pattern"])
        self.assertEqual(undecided("export import a = b.c;"), ["export"])
        self.assertEqual(exports("export = whole;"), [("=", "whole", "commonjs", False, None)])

    def test_what_a_commonjs_module_exports(self):
        text = "\n".join([
            "function local() { return 1; }",
            "exports.first = function () { return 1; };",
            "module.exports.second = (a) => a;",
            "exports.third = exports.fourth = void 0;",
            "module.exports = { local, renamed: local, method() {}, 'quoted': 1 };",
        ])
        self.assertEqual([item[:3] for item in exports(text, "a.cjs")], [
            ("first", "first", "commonjs"), ("second", "second", "commonjs"), ("third", "third", "commonjs"),
            ("fourth", "fourth", "commonjs"), ("local", "local", "commonjs"), ("renamed", "renamed", "commonjs"),
            ("method", "method", "commonjs"), ("quoted", "quoted", "commonjs")])
        found = {item["name"]: item["exported"] for item in es_modules.read(text, "a.cjs")["functions"]}
        self.assertEqual(found, {"local": True, "first": True, "second": True})
        self.assertEqual(exports("module.exports = whole;", "a.cjs"), [("=", "whole", "commonjs", False, None)])
        for text in ("module.exports = { ...others, own };", "module.exports = require('./other');"):
            with self.subTest(text=text):
                self.assertEqual(undecided(text, "a.cjs"), ["module_exports"])
                self.assertEqual([item[0] for item in exports(text, "a.cjs")], ["="])


class FunctionTests(unittest.TestCase):
    def test_the_functions_of_a_module_with_their_bodies(self):
        text = "\n".join([
            "export function plain(a: number, b = { c: 1 }): { r: number } { return { r: a }; }",
            "async function* made<T extends { k: string }>(x: T): AsyncGenerator<T> { yield x; }",
            "export const arrow = async (x: number): Promise<number> => { return x; };",
            "const short = (x: number) => x + 1;",
            "const single = x => x * 2",
            "const chained = (xs: number[]) =>",
            "  xs",
            "    .map((x) => x * 2)",
            "    .filter(Boolean)",
            "let after = 3",
            "const typed: (a: string) => void = (a) => { use(a); };",
            "const curried =",
            "  <T>(first: string, second: Map<string, T>) =>",
            "  (value: string | undefined): Result<T | undefined, Failure> => {",
            "    return call<T, Failure>(value);",
            "  };",
            "const listed = (): readonly { a: string; b: string }[] => [];",
            "const old = function inner() { return 1; };",
            "const guarded = (a: unknown): a is string => typeof a === 'string';",
            "const picked = (a: Kind): Kind extends 'a' ? 1 : 2 => choose(a);",
            "const built = (a: string) => build<First, Second>(a);",
            "const value = compute((a) => a), other = cond ? (a) => 1 : (b) => 2;",
        ])
        self.assertEqual(functions(text), {
            "plain": ("function", "block", "{ return { r: a }; }"),
            "made": ("function", "block", "{ yield x; }"),
            "arrow": ("function", "block", "{ return x; }"),
            "short": ("function", "expression", "x + 1"),
            "single": ("function", "expression", "x * 2"),
            "chained": ("function", "expression", "xs\n    .map((x) => x * 2)\n    .filter(Boolean)"),
            "typed": ("function", "block", "{ use(a); }"),
            "curried": ("function", "expression", "(value: string | undefined): Result<T | undefined, Failure> => {\n"
                                                  "    return call<T, Failure>(value);\n  }"),
            "listed": ("function", "expression", "[]"),
            "old": ("function", "block", "{ return 1; }"),
            "guarded": ("function", "expression", "typeof a === 'string'"),
            "picked": ("function", "expression", "choose(a)"),
            "built": ("function", "expression", "build<First, Second>(a)"),
        })
        record = es_modules.read(text, "a.ts")
        self.assertEqual((record["complete"], record["undecided"]), (True, []))
        self.assertEqual({item["name"]: (item["exported"], item["async"]) for item in record["functions"][:3]},
                         {"plain": (True, False), "made": (False, True), "arrow": (True, True)})

    def test_a_comparison_is_not_followed_as_a_list_of_types(self):
        # A ``<`` after a name may open type arguments (``make<A, B>(c)``). Where a statement's word, an operator
        # of values or a closing bracket comes before any ``>``, it was a comparison. Before, the search went on
        # to a ``>`` of a later statement (the body below swallowed the next line), and in a file without
        # semicolons to the file's end for every comparison.
        for following in ("export const next = (c) => c > (d)", "const next = (c) => c > (d)", "return c > (d)",
                          "if (c) { run(c > (d)) }", "let c = 1 + d > (e)", "c && d > (e)"):
            with self.subTest(following=following):
                text = "const first = (a, b) => a < b\n" + following + "\n"
                self.assertEqual(functions(text)["first"], ("function", "expression", "a < b"))
        self.assertEqual(functions("const first = (a, b) => (a < b)\nconst c = d > (e)\n")["first"][2], "(a < b)")
        # A list of types is still one: with a constant type parameter, a default, a condition, a function type.
        text = "\n".join([
            "const made = (a) => make<Map<string, number>, B | C>(a)",
            "const picked = (a) => pick<A extends B ? C : D, (e: E) => void>(a)",
            "function kept<const T, U = T>(value: T): U { return value }",
        ])
        self.assertEqual(functions(text), {
            "made": ("function", "expression", "make<Map<string, number>, B | C>(a)"),
            "picked": ("function", "expression", "pick<A extends B ? C : D, (e: E) => void>(a)"),
            "kept": ("function", "block", "{ return value }")})
        # And no search is longer than MAX_ANGLE tokens: more than that between ``<`` and ``>`` is no list of types.
        far = "const first = (a, b) => a < b\n" + "more\n" * (es_modules.MAX_ANGLE + 10) + "c > (d)\n"
        self.assertEqual(functions(far)["first"], ("function", "expression", "a < b"))

    def test_a_text_is_read_once_for_all_that_is_asked_of_it(self):
        text = "export const first = (a) => a + 1;\nexport function second() { return 2; }\n"
        with unittest.mock.patch.object(es_modules, "_Lexer", wraps=es_modules._Lexer) as lexer:
            record = es_modules.read(text + "// once\n", "a.ts")
            for function in record["functions"]:
                es_modules.body_at(text + "// once\n", function["line"], function["column"], "a.ts")
            es_modules.calls(text + "// once\n", "a.ts")
            es_modules.names(text + "// once\n", "a.ts")
            self.assertEqual(lexer.call_count, 1)
            again = es_modules.read(text + "// once\n", "a.ts")
            self.assertEqual((lexer.call_count, again), (1, record))
            self.assertIsNot(again["functions"], record["functions"])  # each reading gives a record of its own
            es_modules.read(text + "// once\n", "a.tsx")  # where an element may stand, the tokens are others
            self.assertEqual(lexer.call_count, 2)

    def test_a_body_is_replaced_by_its_offsets(self):
        text = "export function keep() { return 1; }\nexport const gone = (a: number) => {\n  return a * 2;\n};\n" \
               "export const brief = (a: number) => a * 3;\n"
        found = {item["name"]: item for item in es_modules.read(text, "a.ts")["functions"]}
        for name, body in (("brief", "undefined"), ("gone", "{ throw new Error('removed'); }")):  # the later one first
            text = text[:found[name]["body_start"]] + body + text[found[name]["body_end"]:]
        self.assertEqual(text, "export function keep() { return 1; }\nexport const gone = (a: number) => "
                               "{ throw new Error('removed'); };\nexport const brief = (a: number) => undefined;\n")

    def test_the_methods_of_a_class(self):
        text = "\n".join([
            "export default class Thing<T> extends Base<{ a: T }> implements Shape {",
            "  static #count = 0;",
            "  private readonly name: string = 'x';",
            "  static { Thing.#count = 1; }",
            "  constructor(private x: number) { super(); }",
            "  get value(): number { return this.x; }",
            "  static async make<U>(u: U): Promise<Thing<U>> { return new Thing(1); }",
            "  #hidden() { return 2; }",
            "  handler = (e: Event): void => { this.x++; };",
            "  abstract nothing(): void;",
            "  over(a: string): void;",
            "  over(a: any): void { }",
            "  @decorated() marked() { return 3; }",
            "  [Symbol.iterator]() { return null; }",
            "  [key: string]: unknown;",
            "  delete() { return 4; }",
            "}",
            "const Bound = class { run() { return 5; } };",
        ])
        record = es_modules.read(text, "a.ts")
        self.assertEqual([(item["qualified"], item["kind"], item["body"]) for item in record["functions"]], [
            ("Thing::constructor", "method", "block"), ("Thing::value", "method", "block"),
            ("Thing::make", "method", "block"), ("Thing::#hidden", "method", "block"),
            ("Thing::handler", "method", "block"), ("Thing::nothing", "method", "declaration"),
            ("Thing::over", "method", "overload"), ("Thing::over", "method", "block"),
            ("Thing::marked", "method", "block"), ("Thing::delete", "method", "block"), ("Bound::run", "method", "block")])
        self.assertEqual([item["what"] for item in record["undecided"]], ["member"])  # the method with a computed name
        self.assertEqual(record["undecided"][0]["line"], 14)
        made = record["functions"][2]
        self.assertEqual((made["async"], made["exported"], made["line"], made["column"]), (True, False, 7, 2))
        self.assertEqual(text[made["body_start"]:made["body_end"]], "{ return new Thing(1); }")
        self.assertEqual(undecided("export const made = () => class { run() {} };"), ["class"])

    def test_names_and_places_are_the_structure_index_s(self):
        text = "\n".join([
            "export const outer = async (a: number) => {",
            "  function inner() { return a; }",
            "  const deep = () => inner();",
            "  return deep;",
            "};",
            "export async function declared(): Promise<void> {",
            "}",
            "namespace Space.Inner { export function inside() {} }",
            "declare function ambient(a: string): void;",
        ])
        found = {item["qualified"]: item for item in es_modules.read(text, "a.ts")["functions"]}
        self.assertEqual(sorted(found), ["Space::Inner::inside", "ambient", "declared", "outer", "outer::deep", "outer::inner"])
        # An arrow bound to a constant starts at the arrow, a declaration at ``async`` or ``function``; the end
        # is exclusive; a declared function ends with its semicolon.
        places = {name: (item["line"], item["column"], item["end_line"], item["end_column"]) for name, item in found.items()}
        self.assertEqual(places["outer"], (1, 21, 5, 1))
        self.assertEqual(places["outer::deep"], (3, 15, 3, 28))
        self.assertEqual(places["declared"], (6, 7, 7, 1))
        self.assertEqual(places["ambient"], (9, 8, 9, 42))
        self.assertEqual((found["ambient"]["body"], found["ambient"]["body_start"]), ("declaration", None))
        self.assertEqual(text[found["outer"]["start"]:found["outer"]["end"]].splitlines()[0], "async (a: number) => {")

    def test_the_body_at_a_place_the_index_names(self):
        text = "\n".join([
            "const provider = {",
            "  start() { return 1; },",
            "  async stop(): Promise<void> { return; },",
            "  check: (a: number) => a > 0,",
            "  old: function () { return 2; },",
            "};",
            "class Thing { private async run(a: number): Promise<number> { return a; } }",
            "interface Shape { area(): number; }",
            "export const bound = (a) => a;",
        ])
        for (line, column), expected in (((2, 2), ("block", "{ return 1; }")), ((3, 2), ("block", "{ return; }")),
                                         ((4, 2), ("expression", "a > 0")), ((4, 9), ("expression", "a > 0")),
                                         ((5, 2), ("block", "{ return 2; }")), ((7, 14), ("block", "{ return a; }")),
                                         ((8, 18), ("declaration", None)), ((9, 21), ("expression", "a"))):
            with self.subTest(line=line, column=column):
                found = es_modules.body_at(text, line, column, "a.ts")
                self.assertEqual((found["body"], None if found["body_start"] is None
                                  else text[found["body_start"]:found["body_end"]]), expected)
        for line, column in ((1, 0), (1, 6), (6, 0), (40, 0), (2, 3)):  # no function starts there
            with self.subTest(line=line, column=column):
                self.assertIsNone(es_modules.body_at(text, line, column, "a.ts"))


class ResolveTests(unittest.TestCase):
    FILES = frozenset({"src/a.ts", "src/b.tsx", "src/c.js", "src/d/index.ts", "src/e.mts", "src/f.d.ts", "src/g.json",
                       "src/both.js", "src/both.ts", "src/h/index.js", "index.ts", "src/deep/i.ts", "src/j.cts"})

    def test_the_file_a_relative_specifier_names(self):
        for specifier, importer, expected in (
                ("./a", "src/main.ts", "src/a.ts"), ("./a.js", "src/main.ts", "src/a.ts"),
                ("./a.ts", "src/main.ts", "src/a.ts"), ("./b", "src/main.ts", "src/b.tsx"),
                ("./b.js", "src/main.ts", "src/b.tsx"), ("./b.jsx", "src/main.ts", "src/b.tsx"),
                ("./c.js", "src/main.ts", "src/c.js"), ("./c", "src/main.ts", "src/c.js"),
                ("./d", "src/main.ts", "src/d/index.ts"), ("./d/", "src/main.ts", "src/d/index.ts"),
                ("./d/index.js", "src/main.ts", "src/d/index.ts"), ("./e.mjs", "src/main.ts", "src/e.mts"),
                ("./j.cjs", "src/main.ts", "src/j.cts"), ("./f", "src/main.ts", "src/f.d.ts"),
                ("./f.js", "src/main.ts", "src/f.d.ts"), ("./g.json", "src/main.ts", "src/g.json"),
                ("./both.js", "src/main.ts", "src/both.ts"), ("./both", "src/main.ts", "src/both.ts"),
                ("./h", "src/main.ts", "src/h/index.js"), ("..", "src/main.ts", "index.ts"),
                ("../a", "src/deep/i.ts", "src/a.ts"), (".", "src/d/x.ts", "src/d/index.ts"),
                ("./deep/../a.js", "src/main.ts", "src/a.ts")):
            with self.subTest(specifier=specifier, importer=importer):
                self.assertEqual(es_modules.resolve(specifier, importer, self.FILES), expected)

    def test_what_names_no_file_of_the_tree(self):
        for specifier, importer in (("./missing", "src/main.ts"), ("react", "src/main.ts"), ("@scope/a", "src/main.ts"),
                                    ("node:fs", "src/main.ts"), ("../../a", "src/main.ts"), ("/src/a", "src/main.ts"),
                                    ("src/a", "main.ts"), (None, "src/main.ts"), ("./a.mjs", "src/main.ts")):
            with self.subTest(specifier=specifier):
                self.assertIsNone(es_modules.resolve(specifier, importer, self.FILES))
        self.assertEqual((es_modules.is_relative("./a"), es_modules.is_relative("a"), es_modules.is_relative(None)),
                         (True, False, False))


if __name__ == "__main__":
    unittest.main()
