"""A reader of ES modules without a parser: imports, exports and the functions a knockout can replace.

nanolize has no TypeScript parser and takes none. Where a tree has a structure index, the index says
what its files hold. A tree without one (a candidate, a delivery, a designed test) is read here: one
pass over the text that skips strings, template literals, comments, regular-expression literals and
JSX, and then a reading of the tokens that are left.

    read(text, path)                       one record of a file of SUFFIXES
    body_at(text, line, column, path)      the body of the function the structure index places there
    calls(text, path), names(text, path)   the calls a file makes and the names it writes (a designed
                                           test's rules: design_static)
    flow(text, path)                       whether a JavaScript file holds types, as a file of Flow does
    resolve(specifier, importer, files)    the file a relative specifier names inside a tree

The record (JSON, the same words as the structure index where it has them: lines count from one,
columns from zero, an end is exclusive, nested names are joined with ``::``):

    complete    False when a string, a template, a comment or a bracket never closes: what follows
                that place was not read, and nothing may be concluded from its absence
    imports     {specifier, form, type_only, names, line, column, start, end}
                form: static, side_effect, reexport (``export ... from``), dynamic (``import()``),
                require. specifier: None when the argument is no plain string. names: {name, as,
                type_only}, name being ``default``, ``*``, ``=`` (``import x = require()``) or the
                imported name. type_only: ``import type``, or every name is marked ``type``.
                start, end: the offsets in ``text`` of the statement, to its attributes and its semicolon,
                or of the call, to its closing parenthesis (what a strip of the import takes out);
                end is None for an import inside a template's substitution or an element's braces.
    exports     {name, local, kind, type_only, from, line, column}
                name: the public name (``default``; ``*`` for ``export * from``; ``=`` for the module
                itself, ``export =`` and ``module.exports =``). local: the name in this file (in the
                module of ``from``, for a re-export). kind: function, class, constant (const),
                variable (let, var), enum, type_alias, interface, namespace; name (listed, and
                this file does not declare it); expression (a default export of a value); reexport;
                commonjs.
    functions   {name, qualified, kind, exported, async, line, column, end_line, end_column, start,
                end, body, body_start, body_end}
                kind: function (a declaration, or an arrow or function expression bound to a
                name, which starts at the arrow as in the index) or method. qualified:
                ``Outer::inner``, ``Class::method``. exported: the declaration says ``export`` or
                an export list of the file names it; a method never is (ask its class).
                body: block, expression (an arrow's), overload (a signature that a function of
                the same name with a body follows or precedes), declaration (no body at all), and
                body_start/body_end the offsets of the block with its braces, or of the
                expression, in ``text``; start/end the offsets of line/column and its end.
    undecided   {what, line, column}: what was met and not read with certainty. unterminated,
                unbalanced (with complete False); specifier (an import of a computed name); import,
                export (a statement of a form not known here); pattern (an exported destructuring
                that nests); member (a method with a computed name); class (a class without a name);
                module_exports (``module.exports`` is given something that is no list of names).

Not read: methods of object literals and callbacks (no name of their own), decorators (a member
starts after them), what ``Object.defineProperty(exports, ...)`` exports, and ``tsconfig`` paths or a
package's ``exports`` map in ``resolve``.

Where a file may hold elements (JSX_SUFFIXES), ``<`` at the place of a value opens an element or the type
parameters of a function type or of an arrow (``<T>(value: T) => T``), which a Flow file and a ``.tsx``
file both write. It is read as an element, and where that reading does not close on its own tag and the
text has the form of type parameters before a parameter list, as a bracket of types (_Lexer._element_end).

Of Flow, the statements and types that have no other reading are known: ``opaque type`` is a type alias,
``import typeof`` (and ``typeof name`` in a list of imports) imports a type and loads nothing, and
``?Type`` and ``component(...)`` are types, so that a function whose signature holds one has its body.
Not read: Flow's component syntax (``component Name(...) {}``, ``hook useName(...) {}``): an export of
one is undecided, and the function is none of ``functions``.
"""

import bisect
import functools
import posixpath
import re

SUFFIXES = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")
JSX_SUFFIXES = (".tsx", ".jsx", ".js")  # where ``<`` at the place of a value opens an element
# The extension an import is written with, and the source files it then names (TypeScript's order).
WRITTEN_FOR = {".js": (".ts", ".tsx", ".d.ts"), ".jsx": (".tsx",), ".mjs": (".mts", ".d.mts"), ".cjs": (".cts", ".d.cts")}
TRIED = (".ts", ".tsx", ".d.ts", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs", ".json")  # for a specifier without one
# The files a declaration file declares, by its ending: the JavaScript of the same name beside it.
DECLARES = {".d.ts": (".js", ".jsx", ".mjs", ".cjs"), ".d.mts": (".mjs",), ".d.cts": (".cjs",)}

_NAME = re.compile(r"#?(?:[^\W\d]|\$)(?:\w|\$)*")
_NUMBER = re.compile(r"0[xXbBoO][\da-fA-F_]+n?|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?n?")
_FLAGS = re.compile(r"[A-Za-z]*")
_TAG = re.compile(r"[A-Za-z_$][\w$.:-]*")
# The punctuators of more than one character that are read as one token, the longer of two first.
_PUNCTUATOR = re.compile(r"===|!==|\.\.\.|=>|==|!=|<=|>=|&&|\|\||\?\?|\?\.|\+\+|--|\*\*")
_BLANK = re.compile(r"(?:[^\S\n\u2028\u2029]|\ufeff)+")  # white space within a line
# What stands among no type parameters and no type arguments: where one is met, a ``<`` was a comparison.
_NO_TYPE_WORDS = frozenset("export let var function return if for while class else switch case break continue throw try "
                           "catch finally do await yield delete".split())
_NO_TYPE_PUNCTUATORS = frozenset((";", ")", "]", "}", "&&", "||", "==", "===", "!=", "!==", "+", "*", "/", "%", "!", "??", "++",
                                  "--", "**", "<=", ">="))
MAX_ANGLE = 2000  # tokens from a ``<`` to its ``>``: more is no list of types
MAX_TYPE_PARAMETERS = 2000  # characters from a ``<`` to the ``>`` of type parameters, and from there to their ``(``
# How type parameters begin: a name, with its variance before it, and what bounds it or ends the list after it.
_TYPE_PARAMETER = re.compile(r"<\s*[+-]?\s*(?:[^\W\d]|\$)(?:\w|\$)*\s*(?:[>,:=]|extends\b)")
_PAIRS = {"(": ")", "[": "]", "{": "}"}
# A word after which a value starts: ``/`` opens a regular expression there and ``<`` an element. Three of
# them may be names as well (``of``, ``yield``, ``await``), and each of them may be a member's name: what
# such a word is where it stands is asked of what stands around it (_Around, _Lexer._ends_value).
_BEFORE_VALUE = frozenset("return typeof instanceof in of new delete void throw case do else yield await".split())
_HEADS = ("if", "while", "for", "with", "switch", "catch")  # the words whose bracket a statement or a block follows
# How a line may begin that goes on with the expression of the line before, and a word no expression ends with.
_CONTINUES = frozenset((".", "?.", "?", ":", "=", "==", "===", "!=", "!==", "+", "-", "*", "/", "%", "<", ">", "<=", ">=",
                        "&", "|", "^", "&&", "||", "??", "=>", "(", "[", ",", "**"))
_CONTINUING_WORDS = frozenset(("instanceof", "in", "as", "satisfies"))
_OPERATOR_WORDS = frozenset("typeof instanceof in of new delete void throw return await yield as satisfies extends keyof "
                            "is".split())
_TYPE_PREFIXES = ("keyof", "typeof", "readonly", "unique", "infer", "asserts", "new", "abstract")
_MODIFIERS = ("public", "private", "protected", "static", "readonly", "abstract", "override", "declare", "async",
              "accessor", "get", "set")
_DECLARING = ("function", "class", "const", "let", "var", "enum", "type", "interface", "namespace", "module")
# A word before a parenthesis that calls nothing.
_NOT_CALLED = frozenset("if for while switch catch with return typeof await yield void delete in of case throw else do "
                        "function instanceof new extends super import".split())
_MEMBER = (("punct", "."), ("punct", "?."))


class _Unread(Exception):
    """The text does not close what it opens at this offset."""

    def __init__(self, at):
        super().__init__(at)
        self.at = at


class _Around:
    """What stands around the place a reading is at, in one list of tokens: the brackets that are open, what
    each of them is, and whether an arrow without a block of its own is open in it. Kept as the tokens
    come (note), so that nothing is walked back through.

    A level is [kind, arrow, more]. kind: "top" (the text itself), "inner" (code inside a template or an
    element, of which nothing is known from here), "(" (a bracket), "head" (the bracket of ``if``, a
    loop, ``switch``, ``catch``, ``with``) and "for" (that of a ``for``), "[", "block" (a statement's
    block), "object" (a brace where a value stands), "either"
    (a brace behind a colon: a block behind a label or a ``case``, or a value), "fn" (a function's body,
    with ``more``: (written with a star, async, a statement of its own)) and "unknown" (any other brace: a
    class's body, the body of a function written with the type it returns). arrow: None, "unsure", or
    ("arrow", async or None) while an arrow without a block of its own is open at that level.
    """

    def __init__(self, nested):
        self.levels = [["inner" if nested else "top", None, None]]
        self.pairs = {}      # the index of a closing bracket: (the index of its opening one, the level it closed)
        self.pending = None  # the index of an arrow whose body the next token begins
        self.busy = False    # a name is to be looked at too: an arrow is pending, or one is open at this level

    @staticmethod
    def _word(out, k, *words):
        """Whether the token k of ``out`` is one of ``words`` as a word of the language: no member's name."""
        return (k >= 0 and out[k][0] == "name" and out[k][1] in words
                and not (k and out[k - 1][0] == "punct" and out[k - 1][1] in (".", "?.")))

    def _async(self, out, k):
        """Whether ``async`` stands at k of ``out`` and belongs to the token behind it (no line ends between)."""
        return self._word(out, k, "async") and k + 1 < len(out) and not out[k + 1][4]

    def _arrow(self, out, k):
        """Whether the arrow at k of ``out`` is async: True, False, or None where its parameters are not
        told from a type that stands before it (``(a): Type =>``)."""
        if out[k - 1][0] == "name":
            if self._async(out, k - 2):
                return True
            return None if k > 1 and out[k - 2][0] == "punct" and out[k - 2][1] in (":", "|", "&", ">", "]", ".", "?") else False
        if out[k - 1][0] == "punct" and out[k - 1][1] == ")" and k - 1 in self.pairs:
            opened = self.pairs[k - 1][0]
            if self._async(out, opened - 1):
                return True
            return None if opened and out[opened - 1][0] == "punct" and out[opened - 1][1] == ":" else False
        return None

    def _brace(self, out, k):
        """The level that the brace at k of ``out`` opens."""
        if not k:
            return ["block", None, None]
        kind, value = out[k - 1][0], out[k - 1][1]
        if kind == "name":
            if self._word(out, k - 1, "else", "try", "finally", "do"):
                return ["block", None, None]
            if self._word(out, k - 1, "return"):
                return ["either" if out[k][4] else "object", None, None]  # behind a line's end it is a block
            words = _BEFORE_VALUE | _OPERATOR_WORDS
            # ``void`` before a brace is the type a function returns (``f(): void {``): its brace is a body and
            # no object, and an expression ``void {...}`` is in no honest text. ``keyof`` before one is a type
            # (``type K = keyof {a: 1}``), which a line's end closes where an expression would go on. Not told.
            return ["object" if self._word(out, k - 1, *words) and value not in ("extends", "is", "void", "keyof") else "unknown",
                    None, None]
        if kind != "punct":
            return ["unknown", None, None]
        if value in (";", "{"):
            return ["block", None, None]
        if value == "}":
            # Behind a statement a block begins. Behind any other brace (the type a function returns, written
            # as an object) what follows is not told.
            closed = self.pairs[k - 1][1] if k - 1 in self.pairs else ["unknown", None, None]
            return ["block" if closed[0] == "block" or closed[0] == "fn" and closed[2][2] else "unknown", None, None]
        if value == ":":
            return ["either", None, None]
        if value != ")":
            return ["unknown" if value in ("]", ">", "++", "--") else "object", None, None]
        if k - 1 not in self.pairs:
            return ["unknown", None, None]
        opened, closed = self.pairs[k - 1]
        if closed[0] in ("head", "for"):
            return ["block", None, None]

        def star(at):
            return at >= 0 and out[at][0] == "punct" and out[at][1] == "*"

        def function(at, generator):
            # ``function`` at ``at``: (star, async, a statement of its own: nothing that takes a value stands before it)
            first = at - 1 if self._async(out, at - 1) else at
            before = out[first - 1] if first else None
            alone = before is None or before[0] == "punct" and before[1] in (";", "{", "}") or (
                before[0] == "name" and before[1] in ("export", "default") or _Lexer._begins(out, first))
            return ["fn", None, (generator, first != at, alone)]

        j, same_line = opened - 1, not out[k][4]
        if j < 0:
            return ["unknown", None, None]
        kind, value = out[j][0], out[j][1]
        if self._word(out, j, "function"):
            return function(j, False)
        if star(j):  # function* (...) {
            return function(j - 1, True) if self._word(out, j - 1, "function") else ["unknown", None, None]
        named = j
        if kind == "punct" and value == "]":  # a method with a computed name: [name](...) {
            if j not in self.pairs:
                return ["unknown", None, None]
            named = self.pairs[j][0]
        elif kind not in ("name", "string", "number"):
            return ["unknown", None, None]
        if kind == "name" and self._word(out, named - 1, "function"):
            return function(named - 1, False)
        if star(named - 1) and self._word(out, named - 2, "function"):
            return function(named - 2, True)
        if not same_line:
            return ["unknown", None, None]  # a call, and a block on the next line; or a method written so
        # A method: name(...) {, *name(...) {, async name(...) {, on one line.
        starred = star(named - 1)
        return ["fn", None, (starred, self._async(out, named - 1 - starred), False)]

    def note(self, out):
        """Take the token that was put last into ``out``."""
        k = len(out) - 1
        kind, value = out[k][0], out[k][1]
        top = self.levels[-1]
        if self.pending is not None:
            is_async, self.pending = self._arrow(out, self.pending), None
            if kind == "punct" and value == "{":
                self.levels.append(["fn", None, (False, is_async, False), k] if is_async is not None else ["unknown", None, None, k])
                self.busy = False
                return
            top[1] = ("arrow", is_async)
        elif top[1] is not None and _Lexer._begins(out, k):
            top[1] = None  # a statement begins: the arrow before it has ended
        if kind == "punct":
            if value == "(":
                if self._word(out, k - 1, "for") or self._word(out, k - 1, "await") and self._word(out, k - 2, "for"):
                    self.levels.append(["for", None, None])
                else:
                    self.levels.append(["head" if self._word(out, k - 1, *_HEADS) else "(", None, None])
                self.levels[-1].append(k)
            elif value == "[":
                self.levels.append(["[", None, None, k])
            elif value == "{":
                self.levels.append([*self._brace(out, k), k])
            elif value in (")", "]", "}"):
                if len(self.levels) > 1:
                    closed = self.levels.pop()
                    self.pairs[k] = (closed[3] if len(closed) > 3 else k, closed)
            elif value == "=>":
                self.pending = k
            elif value == ";":
                top[1] = None
            elif value == ",":
                top[1] = None
            elif value == ":" and top[1] is not None:
                top[1] = "unsure"  # of a condition: where the arrow before it ends is not told from here
        self.busy = self.pending is not None or self.levels[-1][1] is not None

    def word(self, which):
        """Whether ``yield`` or ``await`` (``which``) is the word of the language here: True, False (a
        name), or None where what stands around does not say. ``yield`` is the word in a function written
        with a star, ``await`` in an async one; inside an arrow without a block of its own ``yield`` is a
        name and ``await`` what the arrow says. At the top of a text ``yield`` is a name; whether
        ``await`` is one there depends on whether the text is a module, which no token says."""
        for kind, arrow, more, *_ in reversed(self.levels):
            if arrow == "unsure":
                return None
            if arrow is not None:
                return False if which == "yield" else arrow[1]
            if kind == "fn":
                return more[0] if which == "yield" else more[1]
            if kind in ("unknown", "inner"):
                return None
            if kind == "top":
                return False if which == "yield" else None
        return None

    def of(self, out, k):
        """Whether the ``of`` at k of ``out`` is the word of ``for (name of values)``: True where it follows
        what ends a value (the name or the pattern that is bound) in the bracket of a ``for``; False where
        nothing that ends a value stands before it (it is an operand) or a statement begins with it; else None."""
        before = out[k - 1] if k else None
        if before is None:
            return False
        if before[0] == "punct":
            ends = before[1] in (")", "]", "}")
            if not ends:
                return False
        else:
            if before[0] == "name" and before[1] in _BEFORE_VALUE | _OPERATOR_WORDS and not self._word(out, k - 1, "of"):
                return False if self._word(out, k - 1, before[1]) else None
            if self._word(out, k - 1, "of"):
                return None
        top = self.levels[-1]
        if top[0] == "for":
            return True
        if out[k][4] and top[0] in ("top", "block", "fn"):
            return False  # a line ended before it, where a statement may begin
        return None


class _Lexer:
    """The tokens of a text: (kind, value, start, end, whether a line ended before it).

    kind: name, string, template, number, regex, jsx, punct. The value of a string or of a template
    is its text when it holds no escape and no substitution, else None. The code inside a template's
    ``${}`` and inside an element's braces is read for where it ends and kept aside (``aside``): an
    import may stand there, a function with a name of its own does not.
    """

    def __init__(self, text, jsx):
        self.text, self.jsx, self.aside = text, jsx, []
        # What was found at a ``<`` (_element_end): type parameters and no element (``types``), or an element,
        # with where it ends and what it kept aside (``elements``). A text that is read a second time, as
        # code, is not asked again at the same place. And how often a text was read as an element (_tags).
        self.types, self.elements, self.readings, self._closing = set(), {}, 0, {}
        self.two_ways = None  # where the reading stopped because a slash or a ``<`` could be read two ways

    def tokens(self):
        out = []
        try:
            first = self.text.find("\n") if self.text.startswith("#!") else 0
            self._code(max(first, 0), False, out)
        except _Unread as stop:
            return out, stop.at
        return out, None

    def _value_next(self, out, around):
        """Whether a value may begin behind the tokens ``out``: True (a ``/`` there opens a regular
        expression and a ``<`` an element), False (they divide and compare), or None where what stands
        around does not say. A text read the wrong way hides what stands between the slashes, or between
        the tags, in a token that nobody reads, or reads code as the text of a string: so where it is None
        and the text could be read as a regular expression or an element, the text is not read to its
        end, and says so (_code). ``!`` behind a value on its line is TypeScript's ``value!``."""
        if not out:
            return True
        last = len(out) - 1
        if last and out[last][0] == "punct" and out[last][1] == "!" and not out[last][4]:
            ends = self._ends_value(out, last - 1, around)
        else:
            ends = self._ends_value(out, last, around)
        return None if ends is None else not ends

    def _ends_value(self, out, k, around):
        """Whether the token k of ``out`` ends a value: True, False, or None where it is not told.

        A closing round bracket ends one, but not the bracket of ``if``, a loop or ``with``: a statement
        follows that. A closing brace ends one where it closes a value (an object), and none where it
        closes a statement's block or a function that is a statement of its own; of any other brace
        it is not told. A word after which a value starts (_BEFORE_VALUE) ends none where it is that
        word: a member's name is none; ``yield``, ``await`` and ``of`` are asked of what stands around
        (_Around.word, _Around.of)."""
        kind, value = out[k][0], out[k][1]
        if kind == "punct":
            if value == ")":
                return around.pairs[k][1][0] not in ("head", "for") if k in around.pairs else None
            if value == "}":
                closed = around.pairs[k][1] if k in around.pairs else ["unknown", None, None]
                if closed[0] == "block" or closed[0] == "fn" and closed[2][2]:
                    return False
                return True if closed[0] == "object" else None
            return value in ("]", "++", "--")
        if kind != "name" or value not in _BEFORE_VALUE:
            return True
        if k and out[k - 1][0] == "punct" and out[k - 1][1] in (".", "?."):
            return True
        if value in ("yield", "await"):
            word = around.word(value)
        elif value == "of":
            word = around.of(out, k)
        else:
            return False
        return None if word is None else not word

    @staticmethod
    def _begins(out, j):
        """Whether a statement begins at the token j of ``out`` because a line ended before it: what stands
        before it is whole, and the token is none that goes on with it."""
        if not j or not out[j][4]:
            return False
        kind, value = out[j - 1][0], out[j - 1][1]
        whole = value in (")", "]", "}", "++", "--") if kind == "punct" else kind != "name" or (
            value not in _BEFORE_VALUE and value not in _OPERATOR_WORDS)
        kind, value = out[j][0], out[j][1]
        return whole and not (kind == "template" or kind == "punct" and value in _CONTINUES
                              or kind == "name" and value in _CONTINUING_WORDS)

    def _element(self, i, out, around):
        """Where the element that starts at i ends, or None where none starts there: a value may begin, and
        the text reads as an element. Where it is not told whether a value may begin and the text reads as
        one, the text is not read to its end."""
        begins = self._value_next(out, around)
        if begins is False:
            return None
        end = self._element_end(i)
        if end is not None and begins is None:
            self.two_ways = i
            raise _Unread(i)
        return end

    def _code(self, i, nested, out):
        text, size, depth, newline, around = self.text, len(self.text), 0, False, _Around(nested)
        while i < size:
            c = text[i]
            if c in "\n\u2028\u2029":
                newline, i = True, i + 1
                continue
            if c.isspace() or c == "\ufeff":
                i = _BLANK.match(text, i).end()
                continue
            start = i
            if c == "/":
                following = text[i + 1:i + 2]
                if following == "/":
                    end = text.find("\n", i)
                    i = size if end < 0 else end
                    continue
                if following == "*":
                    end = text.find("*/", i + 2)
                    if end < 0:
                        raise _Unread(i)
                    newline, i = newline or "\n" in text[i:end], end + 2
                    continue
                end = self._regex(i)
                begins = self._value_next(out, around) if end else False
                if begins is None:
                    self.two_ways = i  # a division or a regular expression: not told, and the two read differently
                    raise _Unread(i)
                if begins:
                    out.append(("regex", None, i, end, newline))
                    newline, i = False, end
                    if around.busy:
                        around.note(out)
                    continue
            if c in "\"'":
                kind, (i, value) = "string", self._string(i)
            elif c == "`":
                kind, (i, value) = "template", self._template(i)
            elif c in "0123456789" or c == "." and text[i + 1:i + 2] in tuple("0123456789"):
                i = _NUMBER.match(text, i).end()
                kind, value = "number", text[start:i]
            elif (named := _NAME.match(text, i)) is not None:
                i = named.end()
                kind, value = "name", text[start:i]
            elif c == "<" and self.jsx and self._opens_element(i) and (end := self._element(i, out, around)) is not None:
                kind, value, i = "jsx", None, end
            else:
                long = _PUNCTUATOR.match(text, i)
                value = c if long is None else long.group()
                if value == "?." and text[i + 2:i + 3] in tuple("0123456789"):
                    value = "?"
                kind, i = "punct", i + len(value)
                if value == "{":
                    depth += 1
                elif value == "}":
                    if nested and not depth:
                        return i
                    depth -= 1
            out.append((kind, value, start, i, newline))
            newline = False
            if kind == "punct" or around.busy:
                around.note(out)
        if nested:
            raise _Unread(size)
        return size

    def _regex(self, i):
        """Where the regular expression that starts at i ends; None when the line has none (a division)."""
        text, size, j, in_class = self.text, len(self.text), i + 1, False
        while j < size:
            c = text[j]
            if c == "\n":
                return None
            if c == "\\":
                j += 2
                continue
            if c == "[":
                in_class = True
            elif c == "]":
                in_class = False
            elif c == "/" and not in_class:
                return _FLAGS.match(text, j + 1).end()
            j += 1
        return None

    def _string(self, i):
        text, size, quote, j = self.text, len(self.text), self.text[i], i + 1
        while j < size:
            c = text[j]
            if c == "\\":
                j += 2
                continue
            if c == quote:
                inner = text[i + 1:j]
                return j + 1, None if "\\" in inner else inner
            if c == "\n":
                break
            j += 1
        raise _Unread(i)

    def _inside(self, j):
        """The offset after the code in braces that opens at j."""
        inner = []
        self.aside.append(inner)
        try:
            return self._code(j + 1, True, inner)
        except _Unread as stop:  # the braces never close: the place is where they open
            raise _Unread(j if stop.at >= len(self.text) else stop.at) from None

    def _template(self, i):
        text, size, j, plain = self.text, len(self.text), i + 1, True
        while j < size:
            c = text[j]
            if c == "\\":
                j, plain = j + 2, False
            elif c == "`":
                return j + 1, text[i + 1:j] if plain else None
            elif c == "$" and text.startswith("{", j + 1):
                j, plain = self._inside(j + 1), False
            else:
                j += 1
        raise _Unread(i)

    def _opens_element(self, i):
        """Whether ``<`` at i, where a value starts, opens an element and no type parameters of an arrow."""
        after = self.text[i + 1:i + 200]
        if after.startswith(">"):
            return True
        name = _TAG.match(after)
        rest = after[name.end():].lstrip() if name else ""
        return bool(name) and not rest.startswith((",", "=")) and not re.match(r"extends\s", rest)

    def _element_end(self, i):
        """Where the element that opens at i ends; None where ``<`` at i opens no element but the type
        parameters of a function type or of an arrow (``<T>(value: T) => T``, after the colon of an
        annotation or as a value).

        Both begin alike, and a file of Flow or a ``.tsx`` file holds both. What stands there is read as
        an element first, as it always was. Where that reading does not close, or closes on the tag of
        another name, and the text has the form of type parameters before a parameter list
        (_type_parameters), it was none: the ``<`` is a bracket of types, and the text after it is code.
        Any other reading that does not close is still one that does not close."""
        if i in self.types:
            return None
        if i in self.elements:
            end, kept = self.elements[i]
            self.aside.extend(kept)
            return end
        shaped = self._type_parameters(i)
        if shaped and not self._closes(i):
            # No tag of its name closes anywhere after it: the reading as an element could only fail, or close on
            # another tag. Said without that reading, which goes through the text to its end.
            self.types.add(i)
            return None
        held = len(self.aside)
        try:
            end, matched = self._tags(i)
        except _Unread:
            if not shaped:
                raise
            end, matched = None, False
        if matched or not shaped:
            self.elements[i] = (end, self.aside[held:])
            return end
        del self.aside[held:]  # what the reading as an element kept aside was no code of an element's braces
        # The text the reading went through is read again as code, and what stands in it with it: each place
        # found to be none is remembered, or every level of such brackets inside one another doubled the work.
        self.types.add(i)
        return None

    def _closes(self, i):
        """Whether a closing tag of the name that ``<`` at i opens with stands anywhere after it."""
        name = _TAG.match(self.text, i + 1)
        if name is None:
            return True
        if name.group() not in self._closing:
            self._closing[name.group()] = re.compile(r"</\s*" + re.escape(name.group()) + r"\s*>")
        return self._closing[name.group()].search(self.text, i) is not None

    def _type_parameters(self, i):
        """Whether the text at i has the form of type parameters that a parameter list follows: ``<``, a
        name with what bounds it (``<T>``, ``<T: Bound>``, ``<+T, U = V>``, ``<T extends U>``), the
        ``>`` that closes it, and ``(``. A statement's end before that ``>`` says that it is none (a
        ``;`` outside the braces of an object type, whose members it may part)."""
        text = self.text
        if _TYPE_PARAMETER.match(text, i) is None:
            return False
        depth, braces, j, last = 0, 0, i, min(len(text), i + MAX_TYPE_PARAMETERS)
        while j < last:
            c = text[j]
            if c == "<":
                depth += 1
            elif c == ">" and text[j - 1] != "=":  # (the ``>`` of an arrow in a bound closes nothing)
                depth -= 1
                if not depth:
                    return text[j + 1:j + 1 + MAX_TYPE_PARAMETERS].lstrip().startswith("(")
            elif c in "{}":
                braces += 1 if c == "{" else -1
            elif c == ";" and braces <= 0:
                return False
            j += 1
        return False

    def _tags(self, i):
        """(where the element that opens at i ends, whether it and the elements in it each close on the
        name they open with)."""
        self.readings += 1
        text, size, j, matched = self.text, len(self.text), i + 1, True
        opened = _TAG.match(text, j)
        if text.startswith(">", j):
            j += 1
        else:
            while True:  # the opening tag with its attributes
                if j >= size:
                    raise _Unread(i)
                c = text[j]
                if c == ">":
                    j += 1
                    break
                if c == "/" and text.startswith("/", j + 1):  # a comment among the attributes, to the line's end
                    end = text.find("\n", j)
                    j = size if end < 0 else end
                    continue
                if c == "/" and text.startswith("*", j + 1):
                    end = text.find("*/", j + 2)
                    if end < 0:
                        raise _Unread(j)
                    j = end + 2
                    continue
                if c == "/" and text.startswith(">", j + 1):
                    return j + 2, matched
                if c in "\"'":
                    end = text.find(c, j + 1)
                    if end < 0:
                        raise _Unread(j)
                    j = end + 1
                elif c == "{":
                    j = self._inside(j)
                elif c == "<" and text[i:j].rstrip().endswith("="):
                    # The value of an attribute that is an element (``icon=<Icon />``): without this its ``/>``
                    # ended the tag it stands in. A ``<`` after a name opens type arguments, and is read on.
                    j, inner = self._tags(j)
                    matched = matched and inner
                else:
                    j += 1
        while j < size:  # its children up to the closing tag
            c = text[j]
            if c == "{":
                j = self._inside(j)
            elif c == "<" and text.startswith("/", j + 1):
                end = text.find(">", j)
                if end < 0:
                    break
                return end + 1, matched and text[j + 2:end].strip() == (opened.group() if opened else "")
            elif c == "<":
                j, inner = self._tags(j)
                matched = matched and inner
            else:
                j += 1
        raise _Unread(i)


class _Lexed:
    """A text as its tokens with their brackets paired: what every reading of one text shares, and changes nothing of."""

    def __init__(self, text, jsx):
        lexer = _Lexer(text, jsx)
        self.tokens, self.stopped = lexer.tokens()
        self.aside, self.two_ways = lexer.aside, lexer.two_ways
        self.lines = [0] + [found.end() for found in re.finditer("\n", text)]
        self.starts = [token[2] for token in self.tokens]
        self.close, self.depth, opened = {}, [], []
        for index, token in enumerate(self.tokens):
            if token[0] == "punct" and token[1] in (")", "]", "}") and opened and _PAIRS[self.tokens[opened[-1]][1]] == token[1]:
                self.close[opened.pop()] = index
            self.depth.append(len(opened))
            if token[0] == "punct" and token[1] in _PAIRS:
                opened.append(index)
        self.unclosed = opened[:1]


@functools.lru_cache(maxsize=2)
def _lexed(text, jsx):
    """The tokens of a text, kept for the next reading of the same text: one file is read for its record, for
    its calls and its names, and once for each body the structure index places in it (body_at)."""
    return _Lexed(text, jsx)


class _Module:
    def __init__(self, text, path):
        self.jsx = str(path).endswith(JSX_SUFFIXES)  # a ``<`` where a value stands may open an element there
        lexed = _lexed(text, self.jsx)
        self.tokens, self.aside, self.size = lexed.tokens, lexed.aside, len(lexed.tokens)
        self.lines, self.starts, self.close, self.depth = lexed.lines, lexed.starts, lexed.close, lexed.depth
        self.record = {"complete": lexed.stopped is None, "imports": [], "exports": [], "functions": [], "undecided": []}
        self.taken, self.declared, self.local, self.scopes = set(), {}, {}, []
        self.typed = False  # whether a function or a declared name was met that is written with a type (flow)
        if lexed.stopped is not None:
            self._undecided("unterminated", lexed.stopped)
        for index in lexed.unclosed:
            self.record["complete"] = False
            self._undecided("unbalanced", self.tokens[index][2])

    # ---- the tokens

    def kind(self, j):
        return self.tokens[j][0] if 0 <= j < self.size else None

    def word(self, j):
        return self.tokens[j][1] if 0 <= j < self.size else None

    def P(self, j, *values):
        return 0 <= j < self.size and self.tokens[j][0] == "punct" and self.tokens[j][1] in values

    def N(self, j, *values):
        return 0 <= j < self.size and self.tokens[j][0] == "name" and self.tokens[j][1] in values

    def _quoted(self, j):
        return self.kind(j) in ("string", "template")

    def _place(self, offset):
        line = bisect.bisect_right(self.lines, offset)
        return line, offset - self.lines[line - 1]

    def _undecided(self, what, offset):
        line, column = self._place(offset)
        self.record["undecided"].append({"what": what, "line": line, "column": column})

    def _angle(self, j):
        """The token after the ``<...>`` that opens at j; None when it does not close.

        It does not close where something stands that no list of types holds (a statement's word, an operator
        of values, a bracket that closes what was open before): the ``<`` was a comparison. Without that,
        every comparison of a file without semicolons was followed to the file's end.
        """
        tokens, close, depth, last = self.tokens, self.close, 0, min(self.size, j + MAX_ANGLE)
        while j < last:
            kind, value = tokens[j][0], tokens[j][1]
            if kind == "punct":
                if value == "<":
                    depth += 1
                elif value == ">":
                    depth -= 1
                    if not depth:
                        return j + 1
                elif value in _PAIRS:
                    if j not in close:
                        return None
                    j = close[j]
                elif value in _NO_TYPE_PUNCTUATORS:
                    return None
            elif kind == "name" and (value in _NO_TYPE_WORDS or value == "const" and not self.P(j - 1, "<", ",")):
                return None
            j += 1
        return None

    def _type(self, j, arrow=False):
        """The token after the type that starts at j; None when its brackets do not close.

        ``arrow``: the type is the return type of an arrow function, whose own ``=>`` follows it. A
        parameter list followed by ``=>`` is then a function type only when another ``=>`` follows what
        it returns.
        """
        asked = 0
        while True:
            # (``?`` before a type is Flow's: the type or nothing. No type of TypeScript's begins with it.)
            while self.P(j, "|", "&", "-", "?") or self.N(j, *_TYPE_PREFIXES) and not self.P(j + 1, "=>", ";", ",", ")", "=") and (
                    not self.P(j + 1, "{") or self.P(self.close.get(j + 1, -2) + 1, "[")):  # ``readonly {...}[]``
                j += 1
            if self.P(j, "<"):  # the type parameters of a function type
                j = self._angle(j)
                if j is None:
                    return None
            if self.P(j, "("):
                if j not in self.close:
                    return None
                after = self.close[j] + 1
                if self.P(after, "=>"):
                    if not arrow:
                        j = after + 1
                        continue
                    rest = self._type(after + 1, True)
                    return rest if rest is not None and self.P(rest, "=>") else after
                j = after
            elif self.P(j, "{", "["):
                if j not in self.close:
                    return None
                j = self.close[j] + 1
            elif self.kind(j) in ("string", "number", "template"):
                j += 1
            elif self.kind(j) == "name":
                # ``import("module")``, and Flow's type of a component: ``component(...props: Props) renders Other``
                called, j = self.word(j), j + 1
                if called in ("import", "component") and self.P(j, "(") and j in self.close:
                    j = self.close[j] + 1
                    if called == "component" and self.N(j, "renders") and not self.tokens[j][4]:
                        j += 1 + self.P(j + 1, "?", "*")
                        continue
                while self.P(j, ".") and self.kind(j + 1) == "name":
                    j += 2
                if self.P(j, "<"):
                    j = self._angle(j)
                    if j is None:
                        return None
            else:
                return j
            while self.P(j, "[") and j in self.close and not self.tokens[j][4]:
                j = self.close[j] + 1
            if self.N(j, "is", "extends") or self.P(j, "|", "&"):
                j += 1
            elif self.P(j, "?"):
                asked, j = asked + 1, j + 1
            elif self.P(j, ":") and asked:
                asked, j = asked - 1, j + 1
            else:
                return j

    def _ends(self, j):
        kind, value = self.tokens[j][0], self.tokens[j][1]
        if kind == "punct":
            return value in (")", "]", "}", "++", "--")
        return kind != "name" or value not in _OPERATOR_WORDS

    def _continues(self, j):
        kind, value = self.tokens[j][0], self.tokens[j][1]
        return kind == "punct" and value in _CONTINUES or kind == "template" or kind == "name" and value in _CONTINUING_WORDS

    def _expression(self, j):
        """The token after the expression that starts at j: a separator, a closing bracket, or the first
        token of a line that neither goes on with the line before nor is gone on to by it."""
        first = j
        while j < self.size:
            kind, value, _, _, newline = self.tokens[j]
            if kind == "punct" and value in (";", ",", ")", "]", "}"):
                return j
            if newline and j > first and self._ends(j - 1) and not self._continues(j):
                return j
            if kind == "punct" and value == "(" and self.P(self.close.get(j, j) + 1, ":"):
                # The parameters of an arrow with a return type: the type's commas separate nothing.
                after = self._type(self.close[j] + 2, True)
                if after is not None and self.P(after, "=>"):
                    j = after
                    continue
            if kind == "punct" and value == "<" and self.kind(j - 1) == "name" and j > first:
                # Type arguments of a call, or of a tag before its template: ``name<A, B>(``, ``tag<A, B>`...```.
                after = self._angle(j)
                if after is not None and (self.P(after, "(") or self.kind(after) == "template"):
                    j = after
                    continue
            if kind == "name" and value in ("as", "satisfies") and j > first and self._ends(j - 1):
                # A type behind ``as`` or ``satisfies``: its commas separate nothing (``as Record<string, Value>``,
                # ``as [A, B]``, ``as {a: 1, b: 2}``, a conditional type). Before: the expression ended at the
                # first of them, and what was written around it left a file that no longer parsed.
                after = self._type(j + 1)
                if after is not None and after > j + 1:
                    if after < self.size and self.tokens[after][4] and not self._continues(after):
                        return after  # the type ends its line, and the next line does not go on with it
                    j = after
                    continue
            if kind == "punct" and value == "<" and not self.jsx and (j == first or not self._ends(j - 1)):
                # Where a value stands in a file without elements: a type assertion (``<Record<A, B>>value``)
                # or the type parameters of an arrow (``<A, B>(a: A) => ...``).
                after = self._angle(j)
                if after is not None:
                    j = after
                    continue
            j = self.close.get(j, j) + 1 if kind == "punct" and value in _PAIRS else j + 1
        return self.size

    # ---- imports

    def _import(self, specifier, form, at, names=(), type_only=False, last=None):
        """Record an import that begins at the offset ``at`` and whose last token is ``last`` (none: it stands
        where no statement stands)."""
        line, column = self._place(at)
        self.record["imports"].append({"specifier": specifier, "form": form, "type_only": bool(type_only),
                                       "names": list(names), "line": line, "column": column, "start": at,
                                       "end": None if last is None else self.tokens[last][3]})
        if specifier is None:
            self._undecided("specifier", at)

    def _closed(self, j):
        """The last token of the import or export statement whose specifier is token j: its attributes
        (``with {...}``) and its semicolon are part of it."""
        if self.N(j + 1, "with", "assert") and self.P(j + 2, "{") and j + 2 in self.close:
            j = self.close[j + 2]
        return j + 1 if self.P(j + 1, ";") else j

    def _call(self, k, form, names=(), type_only=False, at=None):
        """``import(...)`` or ``require(...)`` whose name is token k (``at``: where the statement begins that
        the call ends, ``import name = require(...)``)."""
        first, close = k + 2, self.close.get(k + 1)
        plain = close is not None and self._quoted(first) and (close == first + 1 or self.P(first + 1, ","))
        last = k + 1 if close is None else close
        self._import(self.word(first) if plain else None, form, self.tokens[k][2] if at is None else at, names, type_only,
                     last if at is None else last + self.P(last + 1, ";"))

    def _listed(self, j, typed=False):
        """(name, as, type only, offset) of the names in the braces that open at j."""
        items, item = [], []
        for index in range(j + 1, self.close[j] + 1):
            if self.P(index, ",") or index == self.close[j]:
                items += [item] if item else []
                item = []
            else:
                item.append(self.tokens[index])
        names = []
        for item in items:
            words, only = [token[1] for token in item], typed
            # ``type name`` and Flow's ``typeof name``: the name's type, or the type of its value, and no value
            if item[0][0] == "name" and item[0][1] in ("type", "typeof") and len(words) in (2, 4):
                words, only = words[1:], True
            names.append((words[0], words[2] if len(words) == 3 and words[1] == "as" else words[0], only, item[0][2]))
        return names

    def _read_import(self, k):
        at, j = self.tokens[k][2], k + 1
        if self.P(j, "("):  # in a type (``typeof import()``, ``type X = import()``) it loads nothing
            typed = self.N(k - 1, "typeof") or self.P(k - 1, "|", "&", "<") or self.P(k - 1, "=") and self.N(k - 3, "type")
            return self._call(k, "dynamic", type_only=typed)
        if self.P(j, ".") or self.depth[k]:  # import.meta; a statement stands at the top of the module
            return None
        if self._quoted(j):
            return self._import(self.word(j), "side_effect", at, last=self._closed(j))
        typed = self.N(j, "type") and not self.P(j + 1, ",", "=") and not (self.N(j + 1, "from") and self._quoted(j + 2))
        typed = typed or self.N(j, "typeof")  # Flow's ``import typeof``: the type of what a module exports, which loads nothing
        j, names = j + typed, []
        if self.kind(j) == "name" and (self.word(j) != "from" or self.N(j + 1, "from")):
            names.append({"name": "default", "as": self.word(j), "type_only": typed})
            j += 1
            if self.P(j, "="):
                if not (self.N(j + 1, "require") and self.P(j + 2, "(")):
                    return None  # another name for a member of a namespace: no module is named
                self.taken.add(j + 1)
                names[0]["name"] = "="
                return self._call(j + 1, "require", names, typed, at)
            j += self.P(j, ",")
        if self.P(j, "*") and self.N(j + 1, "as") and self.kind(j + 2) == "name":
            names.append({"name": "*", "as": self.word(j + 2), "type_only": typed})
            j += 3
        elif self.P(j, "{") and j in self.close:
            names += [{"name": name, "as": alias, "type_only": only} for name, alias, only, _ in self._listed(j, typed)]
            j = self.close[j] + 1
        if self.N(j, "from") and self._quoted(j + 1):
            return self._import(self.word(j + 1), "static", at, names,
                                typed or bool(names) and all(name["type_only"] for name in names), self._closed(j + 1))
        return self._undecided("import", at)

    def _read_aside(self):
        """``import()`` and ``require()`` inside a template's substitution or an element's braces."""
        for inner in self.aside:
            for k, token in enumerate(inner[:-1]):
                if token[0] != "name" or token[1] not in ("import", "require") or inner[k + 1][:2] != ("punct", "("):
                    continue
                if k and inner[k - 1][:2] in (("punct", "."), ("punct", "?.")):
                    continue
                plain = k + 3 < len(inner) and inner[k + 2][0] in ("string", "template") and inner[k + 3][:2] in (
                    ("punct", ")"), ("punct", ","))
                self._import(inner[k + 2][1] if plain else None, "dynamic" if token[1] == "import" else "require", token[2])

    # ---- exports

    def _export(self, name, kind, at, local=None, type_only=False, source=None):
        line, column = self._place(at)
        self.record["exports"].append({"name": name, "local": local, "kind": kind, "type_only": bool(type_only),
                                       "from": source, "line": line, "column": column})

    def _alone(self, j):
        """Whether the name at token j is a whole expression."""
        return self.kind(j) == "name" and (j + 1 >= self.size or self.P(j + 1, ";") or self.tokens[j + 1][4])

    def _read_export(self, k):
        if self.depth[k] or self.P(k + 1, ":", "("):
            return None
        at, j = self.tokens[k][2], k + 1
        if self.P(j, "="):
            return self._export("=", "commonjs", at, self.word(j + 1) if self._alone(j + 1) else None)
        if self.N(j, "as") and self.N(j + 1, "namespace"):
            return None
        if self.N(j, "default"):
            return self._read_default(j + 1, at)
        typed = self.N(j, "type") and self.P(j + 1, "{", "*")
        j += typed
        if self.P(j, "*"):
            name, j = "*", j + 1
            if self.N(j, "as") and self.kind(j + 1) in ("name", "string"):
                name, j = self.word(j + 1), j + 2
            if not (self.N(j, "from") and self._quoted(j + 1)):
                return self._undecided("export", at)
            self._export(name, "reexport", at, "*", typed, self.word(j + 1))
            return self._import(self.word(j + 1), "reexport", at, [{"name": "*", "as": name, "type_only": typed}], typed,
                                self._closed(j + 1))
        if self.P(j, "{") and j in self.close:
            after, listed = self.close[j] + 1, self._listed(j, typed)
            if not (self.N(after, "from") and self._quoted(after + 1)):
                for name, alias, only, place in listed:
                    self._export(alias, "name", place, name, only)
                return None
            for name, alias, only, place in listed:
                self._export(alias, "reexport", place, name, only, self.word(after + 1))
            return self._import(self.word(after + 1), "reexport", at,
                                [{"name": name, "as": alias, "type_only": only} for name, alias, only, _ in listed],
                                typed or bool(listed) and all(only for _, _, only, _ in listed), self._closed(after + 1))
        said = len(self.record["undecided"])
        declared = self._declaration(j)
        if not declared and len(self.record["undecided"]) == said:
            return self._undecided("export", at)
        for name, kind, place in declared:
            self._export(name, kind, place, name, kind in ("type_alias", "interface"))
        return None

    def _read_default(self, j, at):
        start = j
        while self.N(j, "async", "abstract") and self.N(j + 1, "function", "class"):
            j += 1
        if self.N(j, "function"):
            name = j + 1 + self.P(j + 1, "*")
            return self._export("default", "function", at,
                                self.word(name) if self.kind(name) == "name" and self.P(name + 1, "(", "<") else None)
        if self.N(j, "class"):
            named = self.kind(j + 1) == "name" and not self.N(j + 1, "extends", "implements")
            return self._export("default", "class", at, self.word(j + 1) if named else None)
        if self.N(j, "interface") and self.kind(j + 1) == "name":
            return self._export("default", "interface", at, self.word(j + 1), True)
        if self._alone(j):
            return self._export("default", "name", at, self.word(j))
        made = self._function(start, name="default", exported=True)
        return self._export("default", "function" if made else "expression", at)

    def _read_commonjs(self, k):
        """``module.exports = ...``, ``module.exports.name = ...`` and ``exports.name = ...`` at token k."""
        at, j = self.tokens[k][2], k
        if self.N(k, "module"):
            if not (self.P(k + 1, ".") and self.N(k + 2, "exports")):
                return
            j = k + 2
            if self.P(j + 1, "="):
                value = j + 2
                if self.P(value, "{") and value in self.close:
                    keys = self._keys(value)
                    for name, place in keys or ():
                        self._export(name, "commonjs", place, name)
                    if keys is None:
                        self._export("=", "commonjs", at)
                        self._undecided("module_exports", at)
                    return
                self._export("=", "commonjs", at, self.word(value) if self._alone(value) else None)
                if not self._alone(value) and not self.N(value, "function", "class", "async"):
                    self._undecided("module_exports", at)
                return
        if self.P(j + 1, ".") and self.kind(j + 2) == "name" and self.P(j + 3, "="):
            self._export(self.word(j + 2), "commonjs", self.tokens[j + 2][2], self.word(j + 2))
            self._function(j + 4, name=self.word(j + 2), exported=True)

    def _keys(self, j):
        """(name, offset) of the keys of the object literal that opens at j; None when one of them is spread."""
        keys, index, close = [], j + 1, self.close[j]
        while index < close:
            if self.P(index, "..."):
                return None
            index += self.N(index, "async", "get", "set") and self.kind(index + 1) in ("name", "string")
            index += self.P(index, "*")
            if self.kind(index) in ("name", "string") and self.word(index):
                keys.append((self.word(index), self.tokens[index][2]))
            elif not self.P(index, ","):
                return None
            while index < close and not self.P(index, ","):
                index = self.close.get(index, index) + 1 if self.P(index, "(", "[", "{") else index + 1
            index += 1
        return keys

    # ---- declarations and functions

    def _exported(self, j):
        j -= 1
        while self.N(j, "declare", "default", "abstract"):
            j -= 1
        return self.N(j, "export") and not self.P(j - 1, ".", "?.")

    def _pattern(self, j, exported):
        """(name, offset) of the names a destructuring that opens at j binds, as far as it does not nest."""
        names, item = [], []
        for index in range(j + 1, self.close[j] + 1):
            if self.depth[index] > self.depth[j] + 1 or self.P(index, "{", "[") and index != self.close[j]:
                if exported and (self.P(index, "{", "[")):
                    self._undecided("pattern", self.tokens[index][2])
                continue
            if self.P(index, ",") or index == self.close[j]:
                bound = [token for token in item if token[0] == "name"]
                if item and item[0][:2] == ("punct", "..."):
                    bound = bound[:1]
                elif len(item) > 2 and item[1][:2] == ("punct", ":"):
                    bound = bound[1:2] if item[0][0] == "name" else bound[:1]
                else:
                    bound = bound[:1]
                names += [(token[1], token[2]) for token in bound]
                item = []
            elif self.depth[index] == self.depth[j] + 1:
                item.append(self.tokens[index])
        return names

    def _declarators(self, k):
        """(name, kind, offset) of what ``const``, ``let`` or ``var`` at token k declares; their functions are recorded."""
        if k in self.declared:
            return self.declared[k]
        found, j = [], k + 1
        kind, exported = "constant" if self.word(k) == "const" else "variable", self._exported(k)
        while True:
            if self.kind(j) == "name":
                names, j = [(self.word(j), self.tokens[j][2])], j + 1
            elif self.P(j, "{", "[") and j in self.close:
                names, j = self._pattern(j, exported), self.close[j] + 1
            else:
                break
            j += self.P(j, "!")
            if self.P(j, ":"):
                self.typed, j = True, self._type(j + 1)
            made = None
            if j is not None and self.P(j, "="):
                made = self._function(j + 1, name=names[0][0], exported=exported) if len(names) == 1 else None
                j = made[1] if made else self._expression(j + 1)
            found += [(name, "function" if made else kind, place) for name, place in names]
            if j is None or not self.P(j, ","):
                break
            j += 1
        self.declared[k] = found
        return found

    def _declaration(self, j):
        """(name, kind, offset) of what the declaration at token j declares; nothing when it is none."""
        while (self.N(j, "declare", "abstract", "async") and self.kind(j + 1) == "name"
               or self.N(j, "opaque") and self.N(j + 1, "type")):
            j += 1
        word, name = self.word(j) if self.kind(j) == "name" else None, j + 1
        # Flow's ``opaque type Name``: a type alias whose definition its module keeps to itself. It may name
        # a supertype (``: Super``) and, where it is only declared, have no definition at all.
        opaque = word == "type" and self.N(j - 1, "opaque")
        if word in ("const", "let", "var") and not self.N(name, "enum"):
            return self._declarators(j)
        kind = {"function": "function", "class": "class", "const": "enum", "enum": "enum", "type": "type_alias",
                "interface": "interface", "namespace": "namespace", "module": "namespace"}.get(word)
        name += self.P(name, "*") if word == "function" else word == "const"
        if kind is None or self.kind(name) != "name":
            return []
        if (word == "function" and not self.P(name + 1, "(", "<")
                or word == "type" and not (self.P(name + 1, "=", "<") or opaque and (
                    self.P(name + 1, ":", ";") or name + 1 >= self.size or self.tokens[name + 1][4]))
                or word == "class" and self.N(name, "extends", "implements")):
            return []
        return [(self.word(name), kind, self.tokens[name][2])]

    def _body(self, j):
        """(form, first token, last token) of the body that starts at token j."""
        if self.P(j, "{") and j in self.close:
            return "block", j, self.close[j]
        return None

    def _shape(self, j):
        """(own name, async, (form, first token of the body, last token), the ``function`` token) of the function
        or arrow whose first token is j; None when the tokens there are none."""
        is_async = self.N(j, "async") and (self.N(j + 1, "function") or self.P(j + 1, "(", "<")
                                           or self.kind(j + 1) == "name" and self.P(j + 2, "=>"))
        j += is_async
        if self.N(j, "function"):
            keyword, own, j = j, None, j + 1
            j += self.P(j, "*")
            if self.kind(j) == "name" and self.P(j + 1, "(", "<"):
                own, j = self.word(j), j + 1
            found = self._signature(j)
            if found and found[0] == "declaration" and self.P(found[2] + 1, ";"):
                found = ("declaration", None, found[2] + 1)  # as the index: a declared function ends with its ``;``
            return found and (own, is_async, found, keyword)
        typed = self.P(j, "<")
        if typed:
            j = self._angle(j)
        if j is None:
            return None
        if self.kind(j) == "name" and self.P(j + 1, "=>"):
            j += 1
        elif self.P(j, "(") and j in self.close:
            typed, j = typed or self._typed_parameters(j), self.close[j] + 1
            if self.P(j, ":"):
                typed, j = True, self._type(j + 1, True)
        else:
            return None
        if j is None or not self.P(j, "=>"):
            return None
        self.typed = self.typed or typed  # an arrow with type parameters, a typed parameter or a return type
        found = self._body(j + 1)
        if found is None:
            end = self._expression(j + 1)
            found = ("expression", j + 1, end - 1) if end > j + 1 else None
        return found and (None, is_async, found, None)

    def _function(self, j, name=None, fallback=None, exported=False, kind="function", start=None):
        """Record the function whose first token is j: (its record, the token after it); None when there is none.

        ``name``: the name it is bound to, which stands before its own; ``fallback``: its name when it has
        none of its own. ``start``: the token its span starts at, when that is not j (a method's modifiers).
        """
        shape = self._shape(j)
        if shape is None:
            return None
        own, is_async, found, keyword = shape
        if keyword is not None:
            self.taken.add(keyword)
        name = name or own or fallback
        if name is None:
            return None
        return self._record(name, kind, exported, is_async, j if start is None else start, found), found[2] + 1

    def _member(self, j):
        """(form, first token of the body, last token) of the member of a class or of an object literal at token j."""
        while self.N(j, *_MODIFIERS) and not self.P(j + 1, "(", "=", ";", ":", "?", "!", "<", "}", ","):
            j += 1
        j += self.P(j, "*")
        if self.kind(j) in ("name", "string", "number"):
            j += 1
        elif self.P(j, "[") and j in self.close:
            j = self.close[j] + 1
        else:
            return None
        j += self.P(j, "?", "!")
        if self.P(j, "(", "<"):
            return self._signature(j)
        shape = None
        if self.P(j, ":"):  # ``key: () => ...`` of an object, ``name: Type = () => ...`` of a class
            shape = self._shape(j + 1)
            j = None if shape else self._type(j + 1)
        if j is not None and self.P(j, "="):
            shape = self._shape(j + 1)
        return shape and shape[2]

    def body_at(self, line, column):
        if not 1 <= line <= len(self.lines):
            return None
        offset = self.lines[line - 1] + column
        j = bisect.bisect_left(self.starts, offset)
        if j >= self.size or self.tokens[j][2] != offset:
            return None
        shape = self._shape(j)
        found = shape[2] if shape else self._member(j)
        if found is None:
            return None
        form, body, last = found
        return {"body": form, "start": offset, "end": self.tokens[last][3],
                "body_start": None if body is None else self.tokens[body][2],
                "body_end": None if body is None else self.tokens[last][3]}

    def _typed_parameters(self, j):
        """Whether a parameter of the list that opens at j is written with its type: a name, or a name and
        ``?``, before a colon, directly in the list (a default, a pattern and a condition hold a colon too,
        after something else)."""
        return any(self.P(k, ":") and self.depth[k] == self.depth[j] + 1
                   and (self.kind(k - 1) == "name" and self.P(k - 2, "(", ",", "...")
                        or self.P(k - 1, "?") and self.kind(k - 2) == "name" and self.P(k - 3, "(", ",", "..."))
                   for k in range(j + 1, self.close[j]))

    def _annotated(self):
        """Whether a round bracket holds, directly, a name with a colon behind it where an item of its list
        begins: ``(value: Type)``, ``(name?: Type, ...)``. That is a parameter with its type or a value
        read as a type wherever it stands (a method of an object literal, which read() does not visit),
        and JavaScript has no such form: a condition's colon follows its ``?`` and a value, a property's
        stands in a brace, a label's and a case's in none or in a brace."""
        inside = []
        for k in range(self.size):
            while inside and self.close[inside[-1]] < k:
                inside.pop()
            if k in self.close:
                inside.append(k)
            elif self.P(k, ":") and inside and self.P(inside[-1], "(") and (
                    self.kind(k - 1) == "name" and self.P(k - 2, "(", ",", "...")
                    or self.P(k - 1, "?") and self.kind(k - 2) == "name" and self.P(k - 3, "(", ",", "...")):
                return True
        return False

    def _signature(self, j):
        """(form, first token of the body, last token) of a function from its type parameters or parameters at j."""
        if self.P(j, "<"):
            self.typed, j = True, self._angle(j)
        if j is None or not self.P(j, "(") or j not in self.close:
            return None
        self.typed = self.typed or self._typed_parameters(j)
        j = self.close[j] + 1
        if self.P(j, ":"):
            self.typed, j = True, self._type(j + 1)
            if j is None:
                return None
        return self._body(j) or ("declaration", None, j - 1)

    def _record(self, name, kind, exported, is_async, first, found):
        form, body, last = found
        start, end = self.tokens[first][2], self.tokens[last][3]
        (line, column), (end_line, end_column) = self._place(start), self._place(end)
        function = {"name": name, "qualified": name, "kind": kind, "exported": bool(exported), "async": bool(is_async),
                    "line": line, "column": column, "end_line": end_line, "end_column": end_column, "start": start,
                    "end": end, "body": form, "body_start": None if body is None else self.tokens[body][2],
                    "body_end": None if body is None else end}
        self.record["functions"].append(function)
        return function

    def _read_function(self, k):
        if k in self.taken:
            return
        start = k - 1 if self.N(k - 1, "async") and not self.tokens[k][4] else k
        self._function(start, fallback="default" if self.N(start - 1, "default") else None, exported=self._exported(start))

    def _read_class(self, k):
        j, name = k + 1, None
        if self.kind(j) == "name" and not self.N(j, "extends", "implements"):
            name, j = self.word(j), j + 1
        elif self.P(k - 1, "=") and self.kind(k - 2) == "name":
            name = self.word(k - 2)
        elif self.N(k - 1, "default") or self.N(k - 1, "abstract") and self.N(k - 2, "default"):
            name = "default"
        while j < self.size and not self.P(j, "{", ";", "}", ")"):
            if self.P(j, "<"):
                j = self._angle(j) or j + 1
            else:
                j = self.close.get(j, j) + 1 if self.P(j, "(", "[") else j + 1
        if not self.P(j, "{") or j not in self.close:
            return
        if name is None:
            self._undecided("class", self.tokens[k][2])
        self.scopes.append((self.tokens[k][2], self.tokens[self.close[j]][3], name))
        self._members(j)

    def _members(self, opened):
        j, close = opened + 1, self.close[opened]
        while j < close:
            if self.P(j, ";"):
                j += 1
                continue
            while self.P(j, "@"):  # a decorator: a name, the names after its dots, its arguments
                j += 1
                while self.kind(j) == "name" and self.P(j + 1, "."):
                    j += 2
                j += self.kind(j) == "name"
                if self.P(j, "(") and j in self.close:
                    j = self.close[j] + 1
            first, flags = j, set()
            while self.N(j, *_MODIFIERS) and not self.P(j + 1, "(", "=", ";", ":", "?", "!", "<", "}"):
                flags.add(self.word(j))
                j += 1
            j += self.P(j, "*")
            if "static" in flags and self.P(j, "{") and j in self.close:  # a block of the class itself
                j = self.close[j] + 1
                continue
            name = None
            if self.kind(j) in ("name", "string", "number"):
                name, j = self.word(j), j + 1
            elif self.P(j, "[") and j in self.close:
                j = self.close[j] + 1
            else:
                # Flow's mark of a field that is only read or only written (``+name: Type``) is a type's too.
                self.typed = self.typed or self.P(j, "+", "-") and self.kind(j + 1) == "name" and self.P(j + 2, ":", "?")
                j = max(j + 1, self._expression(j))
                continue
            j += self.P(j, "?", "!")
            if self.P(j, "(", "<"):
                found = self._signature(j)
                if found is None:
                    j = max(j + 1, self._expression(j))
                elif name is None:
                    self._undecided("member", self.tokens[first][2])
                    j = found[2] + 1
                else:
                    self._record(name, "method", False, "async" in flags, first, found)
                    j = found[2] + 1
                continue
            if self.P(j, ":"):  # a field with its type: a class of JavaScript has no colon behind a member's name
                self.typed, j = True, self._type(j + 1) or j + 1
            if self.P(j, "="):
                made = self._function(j + 1, name=name, kind="method", start=first) if name else None
                j = made[1] if made else max(j + 1, self._expression(j + 1))
            j = max(j, first + 1)

    def _read_namespace(self, k):
        j, names = k + 1, []
        while self.kind(j) == "name":
            names.append(self.word(j))
            j += 1
            if not self.P(j, "."):
                break
            j += 1
        if names and self.P(j, "{") and j in self.close:
            self.scopes.append((self.tokens[k][2], self.tokens[self.close[j]][3], "::".join(names)))

    # ---- the whole

    def read(self):
        for k in range(self.size):
            if self.tokens[k][0] != "name" or self.P(k - 1, ".", "?.") or self.P(k + 1, ":"):
                continue
            word = self.tokens[k][1]
            if word == "import":
                self._read_import(k)
            elif word == "export":
                self._read_export(k)
            elif word == "require":
                if self.P(k + 1, "(") and k not in self.taken and not self.N(k - 1, "function"):
                    self._call(k, "require")
            elif word == "exports" or word == "module" and self.P(k + 1, "."):
                self._read_commonjs(k)
            if word in _DECLARING:
                if not self.depth[k]:
                    for name, kind, _ in self._declaration(k):
                        self.local.setdefault(name, kind)
                if word == "function":
                    self._read_function(k)
                elif word == "class":
                    self._read_class(k)
                elif word in ("const", "let", "var") and not self.N(k + 1, "enum"):
                    self._declarators(k)
                elif word in ("namespace", "module"):
                    self._read_namespace(k)
        self._read_aside()
        return self._finished()

    def _finished(self):
        record, once = self.record, {}
        for export in record["exports"]:
            if export["kind"] == "name":
                export["kind"] = self.local.get(export["local"], "name")
                export["type_only"] = export["type_only"] or export["kind"] in ("type_alias", "interface")
            # The signatures of an overloaded function are one export, at the first of them.
            once.setdefault((export["name"], export["local"], export["kind"], export["from"]), export)
        record["exports"] = list(once.values())
        functions = record["functions"]
        spans = sorted([(start, -end, 0, name, None) for start, end, name in self.scopes]
                       + [(function["start"], -function["end"], 1, function["name"], function) for function in functions],
                       key=lambda span: span[:3])
        around = []
        for start, minus_end, _, name, function in spans:
            while around and around[-1][0] <= start:
                around.pop()
            if function is not None:
                function["qualified"] = "::".join([outer for _, outer in around if outer] + [name])
            around.append((-minus_end, name))
        listed = {export["local"] for export in record["exports"] if export["from"] is None and export["local"]}
        bodies = {function["qualified"] for function in functions if function["body"] in ("block", "expression")}
        for function in functions:
            if function["kind"] == "function" and function["qualified"] in listed:
                function["exported"] = True
            if function["body"] == "declaration" and function["qualified"] in bodies:
                function["body"] = "overload"
        functions.sort(key=lambda function: (function["start"], function["end"]))
        for key in ("imports", "exports", "undecided"):
            record[key].sort(key=lambda item: (item["line"], item["column"]))
        return record


def read(text, path=""):
    """What a file of an ES-module project holds (the record this module's text describes).

    ``path`` is the file's name: its suffix says whether ``<`` may open an element (JSX_SUFFIXES).
    """
    return _Module(text, path).read()


def body_at(text, line, column, path=""):
    """The body of the function that starts at a line and column of ``text``; None when none starts there.

    For a tree with a structure index: the index says where a function, a method or a function of an object
    literal starts (lines from one, columns from zero) and not where its body is. The answer:
    {body, start, end, body_start, body_end} as in a function of ``read``, without ``overload`` (a signature
    alone is a ``declaration`` here).
    """
    return _Module(text, path).body_at(line, column)


def _calls(tokens, place):
    close, opened, found, ended = {}, [], [], {}
    for index, token in enumerate(tokens):
        if token[0] == "punct" and token[1] in _PAIRS:
            opened.append(index)
        elif token[0] == "punct" and token[1] in (")", "]", "}") and opened and _PAIRS[tokens[opened[-1]][1]] == token[1]:
            close[opened.pop()] = index
    for index in sorted(close):
        if tokens[index][1] != "(" or not index:
            continue
        end, j = close[index], index - 1
        j -= tokens[j][0] == "template" and j > 0  # a tagged template between the name and the call
        kind, value = tokens[j][:2]
        if (kind, value) == ("punct", ")") and j in ended:
            name = ended[j] and ended[j] + "()"
        elif kind == "name" and value not in _NOT_CALLED:
            parts = [value]
            while j >= 2 and tokens[j - 1][:2] in _MEMBER and tokens[j - 2][0] == "name":
                j -= 2
                parts.append(tokens[j][1])
            if j and tokens[j - 1][:2] in _MEMBER:
                parts.append("")  # a member of a value that is no name: ``.name``
            name = ".".join(reversed(parts))
            if end + 1 < len(tokens) and tokens[end + 1][:2] == ("punct", "{") or j and tokens[j - 1][:2] == ("name", "function"):
                continue  # the parameters of a function or of a method
        else:
            continue
        ended[end] = name
        plain = index + 1 < end and tokens[index + 1][0] in ("string", "template") and (
            index + 2 == end or tokens[index + 2][:2] == ("punct", ","))
        line, column = place(tokens[j][2])
        found.append({"name": name, "first": tokens[index + 1][1] if plain else None,
                      "new": bool(j and tokens[j - 1][:2] == ("name", "new")), "line": line, "column": column,
                      "start": tokens[index][2], "end": tokens[end][3]})
    return found


def calls(text, path=""):
    """The calls a file makes, a template's substitutions and an element's braces included, in their order.

    {name, first, new, line, column, start, end}. name: the callee as written (``expect``, ``vi.mock``,
    ``this.run``; ``.then`` for a member of a value that is no name); the call of a call's result is that
    call's name with ``()`` (``test.each()``). first: the first argument when it is a plain string.
    new: it follows ``new``. start, end: the offsets of its parentheses, between which the calls of its
    arguments lie. A callee that is no chain of names (``(a || b)(c)``) is not listed.
    """
    module = _Module(text, path)
    found = []
    for tokens in [module.tokens, *module.aside]:
        found += _calls(tokens, module._place)
    return sorted(found, key=lambda call: call["start"])


def names(text, path=""):
    """The names the code of a file writes (variables, members, keys, keywords alike), each once, in their order."""
    module = _Module(text, path)
    return list(dict.fromkeys(token[1] for tokens in [module.tokens, *module.aside] for token in tokens if token[0] == "name"))


# The comments a file begins with, after its interpreter line: where Flow looks for its mark.
_LEADING = re.compile(r"\ufeff?(?:#![^\n]*)?(?:\s+|//[^\n]*|/\*.*?\*/)*", re.S)


def flow(text, path="a.js"):
    """Whether a JavaScript file holds types, as a file of Flow does: it says so in the comments it begins
    with (``@flow``, or ``@noflow``, which marks a file whose types are not checked and are types all the
    same; the word alone, so not ``@flow-compatible``), or the reader meets one: an import or an export
    of a type, a type alias or an interface, type parameters or a return type on a function, a type on a
    declared name, on a parameter, on a field of a class, or a value read as a type (``(value: Type)``).
    In such a file an arrow may be a function type, though the file's suffix is JavaScript's.

    Not seen, in a file that says nothing and shows none of these: a method of an object literal whose
    only type is the one it returns, and the type arguments of a call (``useRef<Type>(null)``, which
    reads as two comparisons)."""
    if re.search(r"@(?:no)?flow(?=\s|\*/|$)", _LEADING.match(text).group()) is not None:
        return True
    module = _Module(text, path)
    record = module.read()
    return (module.typed or module._annotated()
            or any(kind in ("type_alias", "interface") for kind in module.local.values())
            or any(item["type_only"] and item["form"] in ("static", "reexport") for item in record["imports"])
            or any(item["type_only"] for item in record["exports"]))


def two_ways(text, path=""):
    """The line at which the reading of ``text`` stopped because a slash or a ``<`` there could be read two
    ways (a division or a regular expression, a comparison or an element) and what stands around did not
    say which; None for a text that was read to its end, or that stopped for another reason."""
    lexed = _lexed(text, str(path).endswith(JSX_SUFFIXES))
    return None if lexed.two_ways is None else bisect.bisect_right(lexed.lines, lexed.two_ways)


def is_relative(specifier):
    """Whether a specifier names a file by its place beside the importer."""
    return isinstance(specifier, str) and (specifier in (".", "..") or specifier.startswith(("./", "../")))


def declared_by(path, files):
    """The JavaScript file of ``files`` that the declaration file ``path`` declares: the file of the same name
    beside it (``x.mjs`` for ``x.d.mts``). resolve gives the declaration file for an import of such a file,
    as the compiler reads its types there; what runs, and so what an export of it is an export of, is the
    JavaScript file. None for a path that is no declaration file, and for a declaration with no such file
    beside it (the types of what a build makes, or types alone)."""
    if not isinstance(path, str):
        return None
    for ending, written in DECLARES.items():
        if path.lower().endswith(ending):
            return next((path[:-len(ending)] + suffix for suffix in written if path[:-len(ending)] + suffix in files), None)
    return None


def resolve(specifier, importer, files):
    """The file of ``files`` that a relative specifier written in ``importer`` names; None when there is none.

    ``importer`` and ``files`` are paths relative to the tree's root, with ``/``. Tried in TypeScript's
    order: the source files the written extension stands for (``.js`` for ``.ts``), the path itself, the
    path with a source extension, and the directory's ``index`` file. A specifier that is not relative (a
    package, an alias of a ``tsconfig``) names no file here, nor does one that leaves the tree: ``files``
    holds none there.
    """
    if not is_relative(specifier):
        return None
    base = posixpath.normpath(posixpath.join(posixpath.dirname(importer), specifier))
    base = "" if base == "." else base
    candidates = []
    if base and not specifier.endswith("/"):
        stem, suffix = posixpath.splitext(base)
        candidates += [stem + other for other in WRITTEN_FOR.get(suffix, ())] + [base] + [base + other for other in TRIED]
    candidates += [posixpath.join(base, "index" + other) for other in TRIED]
    return next((candidate for candidate in candidates if candidate in files), None)
