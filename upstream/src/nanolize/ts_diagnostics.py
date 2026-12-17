# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an author is told of the TypeScript compiler's errors when an installation step fails.

A step that builds a Node project (``npm run build``, a pack that builds) fails with the compiler's
diagnostics in its output, and in a job the author's self-check does not check under the project's
options: its workspace holds no tsconfig.json of the project, which is the verifier's file (author_selfcheck).
Before, the feedback of such a failure held the step's exit code alone, and a
repair was a guess. Now it names the places, in a closed form (for_author):

- ``file``: a path of the job's own record that the printed path is, whole (placed): one at which the
  candidate's files differ from the original's (the comparison's ``changes``) or that is
  production source of the original (the plan's inventory), and that is nothing the checks read,
  no test by its path, no file of the verifier's and nothing below ``node_modules``. A diagnostic
  anywhere else is counted
  (``elsewhere``) and nothing of it is told: not its path, which may be a test's.
- ``line``, ``column``, ``code``: numbers the compiler printed.
- ``message``: the compiler's sentence for that code, from the table below and not from the output,
  where the printed message is that sentence. Of what the compiler put into it a number is kept,
  and a quoted type only where it is made of the language's own words (``string | undefined``,
  ``any[]``, ``Promise<void>``); every other type, name or path reads ``'…'``. A code that is not
  in the table, or a message that is not its sentence, has no ``message``.

Nothing else of the output is told. The reason is the rule for every text a step prints: it can
carry a test. A diagnostic in a file the author wrote quotes types, and a type can be a test's
(``Type '{ readonly token: "sk-..."; }' is not assignable to type 'number'``, where the author's
file imports a fixture, or a test declares a global type); the compiler's own output also prints
the source line of a diagnostic in a test file. And a step may run code that prints lines of this
form itself. So no word of the output reaches an author: the words are this table's, and what is
filled in is a number or a word of a closed vocabulary. The same holds for the lines a diagnostic
goes on with (``Target requires 2 element(s) but source may have fewer.``): the first two are
told, each where it is a sentence of the table.

A Python job has no such step and its feedback is what it was: only a step that starts with
``{npm}`` or ``{node}`` is read (workflow.NODE_PROGRAMS), and the field is there only where its
output holds a diagnostic.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from . import prompts

LISTED = 20          # diagnostics a feedback names; the rest are counted
MESSAGE = 240        # characters of a diagnostic's message, with the lines it goes on with
CONTINUED = 2        # of those lines, how many are told
CUT = "…"

# The compiler's two forms: without colors (a pipe, as a step's output is) and with them (--pretty).
# The place of the plain form is the last "(line,column)" before ": error TS": a path may hold parentheses
# itself (a route group, app/(auth)/page.tsx).
_PLAIN = re.compile(r"(?P<file>\S[^\n]{0,400}?)\((?P<line>\d{1,7}),(?P<column>\d{1,7})\): "
                    r"error TS(?P<code>\d{1,6}): (?P<message>.*)\Z")
_PRETTY = re.compile(r"(?P<file>[^\s:][^:\n]{0,400}?):(?P<line>\d{1,7}):(?P<column>\d{1,7}) - "
                     r"error TS(?P<code>\d{1,6}): (?P<message>.*)\Z")
_UNPLACED = re.compile(r"error TS\d{1,6}: ")  # a diagnostic without a file: the configuration's, the command line's

# The compiler's own sentences, by code (TypeScript 5.9): {n} stands where it puts a name, a type, a
# path or a number. A message is told only as one of these.
TEMPLATES = {
    1002: "Unterminated string literal.",
    1005: "'{0}' expected.",
    1109: "Expression expected.",
    1128: "Declaration or statement expected.",
    1192: "Module '{0}' has no default export.",
    1259: "Module '{0}' can only be default-imported using the '{1}' flag",
    1361: "'{0}' cannot be used as a value because it was imported using 'import type'.",
    1484: "'{0}' is a type and must be imported using a type-only import when 'verbatimModuleSyntax' is enabled.",
    2200: "The types of '{0}' are incompatible between these types.",
    2300: "Duplicate identifier '{0}'.",
    2304: "Cannot find name '{0}'.",
    2305: "Module '{0}' has no exported member '{1}'.",
    2307: "Cannot find module '{0}' or its corresponding type declarations.",
    2314: "Generic type '{0}' requires {1} type argument(s).",
    2315: "Type '{0}' is not generic.",
    2322: "Type '{0}' is not assignable to type '{1}'.",
    2326: "Types of property '{0}' are incompatible.",
    2328: "Types of parameters '{0}' and '{1}' are incompatible.",
    2339: "Property '{0}' does not exist on type '{1}'.",
    2344: "Type '{0}' does not satisfy the constraint '{1}'.",
    2345: "Argument of type '{0}' is not assignable to parameter of type '{1}'.",
    2349: "This expression is not callable.",
    2351: "This expression is not constructable.",
    2352: "Conversion of type '{0}' to type '{1}' may be a mistake because neither type sufficiently overlaps with the other. If this was intentional, convert the expression to 'unknown' first.",
    2353: "Object literal may only specify known properties, and '{0}' does not exist in type '{1}'.",
    2355: "A function whose declared type is neither 'undefined', 'void', nor 'any' must return a value.",
    2362: "The left-hand side of an arithmetic operation must be of type 'any', 'number', 'bigint' or an enum type.",
    2363: "The right-hand side of an arithmetic operation must be of type 'any', 'number', 'bigint' or an enum type.",
    2365: "Operator '{0}' cannot be applied to types '{1}' and '{2}'.",
    2366: "Function lacks ending return statement and return type does not include 'undefined'.",
    2367: "This comparison appears to be unintentional because the types '{0}' and '{1}' have no overlap.",
    2375: "Type '{0}' is not assignable to type '{1}' with 'exactOptionalPropertyTypes: true'. Consider adding 'undefined' to the types of the target's properties.",
    2379: "Argument of type '{0}' is not assignable to parameter of type '{1}' with 'exactOptionalPropertyTypes: true'. Consider adding 'undefined' to the types of the target's properties.",
    2393: "Duplicate function implementation.",
    2412: "Type '{0}' is not assignable to type '{1}' with 'exactOptionalPropertyTypes: true'. Consider adding 'undefined' to the type of the target.",
    2415: "Class '{0}' incorrectly extends base class '{1}'.",
    2416: "Property '{0}' in type '{1}' is not assignable to the same property in base type '{2}'.",
    2420: "Class '{0}' incorrectly implements interface '{1}'.",
    2430: "Interface '{0}' incorrectly extends interface '{1}'.",
    2440: "Import declaration conflicts with local declaration of '{0}'.",
    2451: "Cannot redeclare block-scoped variable '{0}'.",
    2454: "Variable '{0}' is used before being assigned.",
    2459: "Module '{0}' declares '{1}' locally, but it is not exported.",
    2461: "Type '{0}' is not an array type.",
    2488: "Type '{0}' must have a '[Symbol.iterator]()' method that returns an iterator.",
    2495: "Type '{0}' is not an array type or a string type.",
    2503: "Cannot find namespace '{0}'.",
    2531: "Object is possibly 'null'.",
    2532: "Object is possibly 'undefined'.",
    2533: "Object is possibly 'null' or 'undefined'.",
    2538: "Type '{0}' cannot be used as an index type.",
    2540: "Cannot assign to '{0}' because it is a read-only property.",
    2548: "Type '{0}' is not an array type or does not have a '[Symbol.iterator]()' method that returns an iterator.",
    2549: "Type '{0}' is not an array type or a string type or does not have a '[Symbol.iterator]()' method that returns an iterator.",
    2551: "Property '{0}' does not exist on type '{1}'. Did you mean '{2}'?",
    2552: "Cannot find name '{0}'. Did you mean '{1}'?",
    2554: "Expected {0} arguments, but got {1}.",
    2555: "Expected at least {0} arguments, but got {1}.",
    2556: "A spread argument must either have a tuple type or be passed to a rest parameter.",
    2558: "Expected {0} type arguments, but got {1}.",
    2559: "Type '{0}' has no properties in common with type '{1}'.",
    2564: "Property '{0}' has no initializer and is not definitely assigned in the constructor.",
    2571: "Object is of type 'unknown'.",
    2578: "Unused '@ts-expect-error' directive.",
    2589: "Type instantiation is excessively deep and possibly infinite.",
    2590: "Expression produces a union type that is too complex to represent.",
    2618: "Source has {0} element(s) but target requires {1}.",
    2619: "Source has {0} element(s) but target allows only {1}.",
    2620: "Target requires {0} element(s) but source may have fewer.",
    2677: "A type predicate's type must be assignable to its parameter's type.",
    2678: "Type '{0}' is not comparable to type '{1}'.",
    2683: "'this' implicitly has type 'any' because it does not have a type annotation.",
    2684: "The 'this' context of type '{0}' is not assignable to method's 'this' of type '{1}'.",
    2688: "Cannot find type definition file for '{0}'.",
    2693: "'{0}' only refers to a type, but is being used as a value here.",
    2694: "Namespace '{0}' has no exported member '{1}'.",
    2698: "Spread types may only be created from object types.",
    2707: "Generic type '{0}' requires between {1} and {2} type arguments.",
    2717: "Subsequent property declarations must have the same type.  Property '{0}' must be of type '{1}', but here has type '{2}'.",
    2721: "Cannot invoke an object which is possibly 'null'.",
    2722: "Cannot invoke an object which is possibly 'undefined'.",
    2723: "Cannot invoke an object which is possibly 'null' or 'undefined'.",
    2724: "'{0}' has no exported member named '{1}'. Did you mean '{2}'?",
    2739: "Type '{0}' is missing the following properties from type '{1}': {2}",
    2740: "Type '{0}' is missing the following properties from type '{1}': {2}, and {3} more.",
    2741: "Property '{0}' is missing in type '{1}' but required in type '{2}'.",
    2742: "The inferred type of '{0}' cannot be named without a reference to '{1}'. This is likely not portable. A type annotation is necessary.",
    2749: "'{0}' refers to a value, but is being used as a type here. Did you mean 'typeof {0}'?",
    2769: "No overload matches this call.",
    2772: "Overload {0} of {1}, '{2}', gave the following error.",
    2774: "This condition will always return true since this function is always defined. Did you mean to call it instead?",
    2790: "The operand of a 'delete' operator must be optional.",
    2792: "Cannot find module '{0}'. Did you mean to set the 'moduleResolution' option to 'nodenext', or to add aliases to the 'paths' option?",
    2794: "Expected {0} arguments, but got {1}. Did you forget to include 'void' in your type argument to 'Promise'?",
    2802: "Type '{0}' can only be iterated through when using the '--downlevelIteration' flag or with a '--target' of 'es2015' or higher.",
    2834: "Relative import paths need explicit file extensions in ECMAScript imports when '--moduleResolution' is 'node16' or 'nodenext'. Consider adding an extension to the import path.",
    2835: "Relative import paths need explicit file extensions in ECMAScript imports when '--moduleResolution' is 'node16' or 'nodenext'. Did you mean '{0}'?",
    4060: "Return type of exported function has or is using private name '{0}'.",
    4078: "Parameter '{0}' of exported function has or is using private name '{1}'.",
    4082: "Default export of the module has or is using private name '{0}'.",
    4104: "The type '{0}' is 'readonly' and cannot be assigned to the mutable type '{1}'.",
    4114: "This member must have an 'override' modifier because it overrides a member in the base class '{0}'.",
    5097: "An import path can only end with a '{0}' extension when 'allowImportingTsExtensions' is enabled.",
    6133: "'{0}' is declared but its value is never read.",
    6138: "Property '{0}' is declared but its value is never read.",
    6192: "All imports in import declaration are unused.",
    6196: "'{0}' is declared but never used.",
    6198: "All destructured elements are unused.",
    7005: "Variable '{0}' implicitly has an '{1}' type.",
    7006: "Parameter '{0}' implicitly has an '{1}' type.",
    7008: "Member '{0}' implicitly has an '{1}' type.",
    7015: "Element implicitly has an 'any' type because index expression is not of type 'number'.",
    7016: "Could not find a declaration file for module '{0}'. '{1}' implicitly has an 'any' type.",
    7017: "Element implicitly has an 'any' type because type '{0}' has no index signature.",
    7019: "Rest parameter '{0}' implicitly has an 'any[]' type.",
    7022: "'{0}' implicitly has type 'any' because it does not have a type annotation and is referenced directly or indirectly in its own initializer.",
    7023: "'{0}' implicitly has return type 'any' because it does not have a return type annotation and is referenced directly or indirectly in one of its return expressions.",
    7030: "Not all code paths return a value.",
    7031: "Binding element '{0}' implicitly has an '{1}' type.",
    7034: "Variable '{0}' implicitly has type '{1}' in some locations where its type cannot be determined.",
    7053: "Element implicitly has an 'any' type because expression of type '{0}' can't be used to index type '{1}'.",
    7057: "'yield' expression implicitly results in an 'any' type because its containing generator lacks a return-type annotation.",
    9005: "Declaration emit for this file requires using private name '{0}'. An explicit type annotation may unblock declaration emit.",
    9006: "Declaration emit for this file requires using private name '{0}' from module '{1}'. An explicit type annotation may unblock declaration emit.",
    9007: "Function must have an explicit return type annotation with --isolatedDeclarations.",
    9008: "Method must have an explicit return type annotation with --isolatedDeclarations.",
    9010: "Variable must have an explicit type annotation with --isolatedDeclarations.",
    9011: "Parameter must have an explicit type annotation with --isolatedDeclarations.",
    18046: "'{0}' is of type 'unknown'.",
    18047: "'{0}' is possibly 'null'.",
    18048: "'{0}' is possibly 'undefined'.",
    18049: "'{0}' is possibly 'null' or 'undefined'.",
}

# What a quoted type may be made of to be shown: the language's own words, and punctuation.
_WORDS = frozenset("""
    string number boolean bigint symbol undefined null void never unknown any object true false this
    readonly keyof unique typeof infer extends is asserts new abstract
    Array ReadonlyArray Promise PromiseLike Record Partial Required Readonly Pick Omit Exclude Extract NonNullable
    Parameters ReturnType InstanceType Awaited Map Set WeakMap WeakSet ReadonlyMap ReadonlySet Date RegExp Error
    Function Object String Number Boolean Symbol BigInt Iterable Iterator IterableIterator AsyncIterable
    AsyncIterator Generator AsyncGenerator ArrayLike ArrayBuffer Uint8Array Buffer
    await async import type export default const let var function class interface enum namespace module
    override static public private protected declare return yield delete super in of as satisfies
""".split())
_TOKEN = re.compile(r"[A-Za-z_$][\w$]*|[ |&\[\]<>,?:()=>{};.*!+\-/%^~]")
_SLOT = re.compile(r"'\{\d\}'|\{\d\}")


def _pattern(template):
    """The expression a printed message matches where it is the compiler's sentence ``template``,
    with one group for each place the compiler fills in, and whether each is a quoted place."""
    parts, quoted, last = [], [], 0
    for slot in _SLOT.finditer(template):
        parts.append(re.escape(template[last:slot.start()]))
        quoted.append(slot.group().startswith("'"))
        parts.append("'(.*?)'" if quoted[-1] else "(.*?)")
        last = slot.end()
    parts.append(re.escape(template[last:]))
    return re.compile("".join(parts) + r"\Z", re.S), tuple(quoted)


_SENTENCES = {code: (template, *_pattern(template)) for code, template in TEMPLATES.items()}


def _shown(text, quoted):
    """What is told of one thing the compiler filled into its sentence: a number as it is; a quoted
    type that is made of the language's own words alone; of anything else, that something stood
    there."""
    if not quoted:
        return text if re.fullmatch(r"\d{1,9}", text) else CUT
    position = 0
    while position < len(text):
        token = _TOKEN.match(text, position)
        if token is None or (token.group()[0].isalpha() or token.group()[0] in "_$") and token.group() not in _WORDS:
            return CUT
        position = token.end()
    return text if text and len(text) <= 80 else CUT


def _said(message, codes):
    """The compiler's sentence that the printed ``message`` is, of the sentences of ``codes``, with
    what may be shown of what it filled in (_shown); None where the message is none of them."""
    for code in codes:
        if code not in _SENTENCES:
            continue
        template, pattern, quoted = _SENTENCES[code]
        found = pattern.match(message)
        if found is None:
            continue
        fills = iter(zip(found.groups(), quoted))

        def filled(slot):
            text, in_quotes = next(fills)
            return "'" + _shown(text, True) + "'" if in_quotes else _shown(text, False)
        return _SLOT.sub(filled, template)
    return None


def read(text):
    """The compiler's diagnostics in a step's output ``text``, in the order printed and each once:
    ([{"file", "line", "column", "code", "message"?}], how many more have no file). ``file`` is the
    path as printed, which no author is told (placed). ``message`` is there only where the printed
    one is the compiler's sentence for the code (_said), followed by at most CONTINUED of the
    indented lines right below it, each where it is a sentence of the table too; cut at MESSAGE."""
    lines, found, seen, unplaced = str(text or "").splitlines(), [], set(), 0
    for index, line in enumerate(lines):
        head = _PLAIN.match(line) or _PRETTY.match(line)
        if head is None:
            unplaced += bool(_UNPLACED.match(line))
            continue
        item = {"file": head["file"], "line": int(head["line"]), "column": int(head["column"]), "code": "TS" + head["code"]}
        key = tuple(item.values())
        if key in seen:
            continue
        seen.add(key)
        said = _said(head["message"], [int(head["code"])])
        if said is not None:
            for more in lines[index + 1:index + 1 + CONTINUED]:
                goes_on = _said(more.strip(), TEMPLATES) if more[:2] == "  " and more.strip() else None
                if goes_on is None:
                    break
                said += " " + goes_on
            item["message"] = said if len(said) <= MESSAGE else said[:MESSAGE - 1] + CUT
        found.append(item)
    return found, unplaced


def own_files(plan, report):
    """The paths a diagnostic may be placed at for an author: where the candidate's files differ from
    the original's (the comparison ``report``'s ``changes``) and the original's production source
    (the ``plan``'s inventory), without what the checks read (the comparison's
    ``verification_input_paths``: a test, a fixture, a directory of them), what is a test by its
    path, a file of the verifier's in a Node project, or anything below node_modules. The verifier
    puts the original's own tests and configuration into every candidate, so none of them differs
    there; the record of what the checks read and the rules by name stand beside that, for a
    candidate that was compared without one of them."""
    from .repository import classify
    from .verification import verifier_file
    report = report if isinstance(report, dict) else {}
    changes = report.get("changes") if isinstance(report.get("changes"), dict) else {}
    names = {name for name in changes.get("files") or [] if isinstance(name, str)}
    names |= {name for name in (plan.get("inventory") or {}) if isinstance(name, str)}
    read = [name.rstrip("/") for name in report.get("verification_input_paths") or [] if isinstance(name, str) and name.strip("/")]
    return frozenset(name for name in names
                     if "node_modules" not in PurePosixPath(name).parts and classify(name) != "test"
                     and not verifier_file(name, frozenset({"node"}))
                     and not any(name == path or name.startswith(path + "/") for path in read))


def placed(printed, files):
    """The path of ``files`` that a diagnostic's printed path is, or None. Only the whole path as the
    compiler writes it from the top of the copy the step built (where ``npm run`` starts a
    script), with or without ``./`` before it: never a path that ends with one of ``files`` or
    that one of ``files`` ends with. ``test/src/index.ts`` is a test's file and not the author's
    ``src/index.ts``, and its error is none of the author's (before, the end of the printed path
    was matched, and a test's error was told as one in the author's file). A path printed from
    another directory (absolute, from above the tree, from inside a package) is placed nowhere:
    the record of a step does not say where it ran, so such a diagnostic is counted and not told."""
    path = str(printed).replace("\\", "/")
    parts = [part for part in path.split("/") if part not in ("", ".")]
    if path.startswith("/") or not parts:  # an absolute path is never one of the tree's, whatever it ends with
        return None
    name = "/".join(parts)
    return name if name in files else None


def for_author(text, files, cut=False):
    """What an author is told of the compiler's diagnostics in a failed step's output ``text``
    (the module's text states the form), or {} where it holds none: at most LISTED of those placed
    in ``files`` (own_files), ``more`` for the others placed there, and ``elsewhere`` for those
    placed anywhere else or nowhere. ``cut``: the step's output was kept only in part, which the
    field then says (``output_cut``): the counts are of what was kept."""
    found, unplaced = read(text)
    if not found and not unplaced:
        return {}
    own = [{**item, "file": place} for item in found for place in [placed(item["file"], files)] if place is not None]
    elsewhere = len(found) - len(own) + unplaced
    return {"note": prompts.text("author.feedback.typescript_errors"), "errors": own[:LISTED],
            **({"more": len(own) - LISTED} if len(own) > LISTED else {}),
            **({"elsewhere": elsewhere} if elsewhere else {}), **({"output_cut": True} if cut else {})}


def of_step(plan, report, check, result):
    """{"typescript_errors": for_author} for the failed installation step ``check`` with its
    ``result``, or {}: only a step that starts a Node or its npm is read, and only where its output
    holds a diagnostic. A Python job's steps are none, and its feedback is what it was."""
    from .repair_policy import _text
    from .workflow import NODE_PROGRAMS
    argv = check.get("argv") if isinstance(check, dict) else None
    if not isinstance(argv, list) or not argv or argv[0] not in NODE_PROGRAMS or not isinstance(result, dict):
        return {}
    told = for_author(_text(result), own_files(plan, report), cut=bool(result.get("output_truncated")))
    return {"typescript_errors": told} if told else {}
