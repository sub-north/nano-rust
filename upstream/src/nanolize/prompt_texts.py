# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The texts an agent reads that live in the code, found by reading the package's own source.

The prompt catalog holds what a role is told before it acts. What it is told afterwards (why a file was
refused, what to do next, how to read a result), every tool's description and the programs handed over
as files stay in Python, beside the code that decides them (prompts/README.md). This module makes them
visible in one place without moving any: ``texts(role)`` lists them with the file and line where each
lives, ``search`` finds a word in them, in the catalog and in the skills, and ``digests`` pins their bytes
(``nanolize prompts show ROLE`` and ``find WORD``, docs/prompts.md, tests/prompt_texts.json).

How the list is made. Every Python file of the package is parsed, never imported. A *text* is a maximal
expression of string constants joined by ``+``, ``%``, an f-string or a choice between two wordings; a
docstring is no text, but an MCP tool's, which is its description. Each text of ``MIN`` literal characters
or more is given a kind and its readers, first by what it syntactically is (an exception's message, a
pattern or a name without a space, command-line help, an event of a job's record, a job tool's summary
or refusal), then by the declaration of the place it stands in (prompt_text_readers.READERS: file, then the constant or function,
optionally the dictionary key or the first words). The strings of the package's JSON files are read the
same way. A text no rule decides is *undeclared*, and a test refuses it: whoever adds a text of that
length in a place nothing declares has to say who reads it. A text that moves into the catalog simply
disappears from here and shows as an entry.

What is listed for a role (``LISTED``) is what a model is given to act on; the rest (``UNLISTED``) is found
with ``search(..., everything=True)`` alone, among it the texts of kind ``status``, which are read on the progress
page and by whoever follows a job. Why those kinds are not listed, which of them models read all the same, and
what the completeness test can and cannot see is said once, on the page it is written into (``HOW`` in
scripts/sync_prompt_docs.py, the last section of docs/prompts.md).
"""

from __future__ import annotations

import hashlib
import json
import re

MIN = 40  # literal characters from which a text is looked at wherever it stands
SHORT = 15  # ... and where a rule lists it for a reader (a short reason, a part of a sentence the code joins)
LISTED = ("prompt part", "feedback", "refusal", "note", "next step", "contract sentence", "parameter description",
          "program", "tool description", "job-tool summary")
UNLISTED = ("status", "error", "people", "code")
UNKNOWN = "unknown"  # in place of a role: the listed texts whose reader is not known
KIND_TITLES = {
    "prompt part": "words the code adds to a prompt or a payload",
    "feedback": "what a producer is told of its work, and how to read it",
    "refusal": "why a file, a draft, a call or an action was refused",
    "note": "a remark given with a payload or a result: how to read it, what to mind",
    "next step": "what to do next",
    "contract sentence": "a sentence a conversion writes into a capability's contract",
    "parameter description": "what a job tool's parameter means",
    "program": "a program handed over as a file",
    "tool description": "an MCP tool's description (its docstring)",
    "job-tool summary": "a job tool's summary",
}
_ERRORS = ("Error", "Exception", "Exit", "Refused", "Exceeded", "Incomplete")  # how the package's exceptions end
_COMMAND_LINE = {"ArgumentParser", "add_parser", "add_argument", "add_subparsers", "add_argument_group",
                 "add_mutually_exclusive_group"}
_VALUE = re.compile(r"\{[^{}]*\}")  # where a text shows a value the code puts in
_SCANNED = None  # the texts of the package's files, read once: the package does not change while a process runs
_CLASSIFIED = None  # (the scan, a copy of the table, what classify made of them)


def _sources():
    """(path relative to the package, its text) for every Python and JSON file of the package but the catalog.
    An installation without its files (an archive) has none to read here."""
    from importlib.resources import files

    package = files(__package__)
    pending = [("", package)]
    while pending:
        prefix, directory = pending.pop()
        for item in sorted(directory.iterdir(), key=lambda entry: entry.name):
            if item.is_dir():
                if item.name != "__pycache__":
                    pending.append((prefix + item.name + "/", item))
            elif item.name.endswith((".py", ".json")) and prefix + item.name != "prompts/prompts.json":
                try:
                    yield prefix + item.name, item.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue


def _is_text(node):
    import ast

    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _is_text(node.left) or _is_text(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return _is_text(node.left)
    if isinstance(node, ast.IfExp):
        return _is_text(node.body) or _is_text(node.orelse)
    return False


def _shown(node):
    """(the text as it reads, its literal characters). ``{name}`` stands where the code inserts a value and
    ``[one | other]`` where it chooses between two wordings. Only names are written out, so that the text, and
    with it its digest, is the same under every Python version."""
    import ast

    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, len(node.value)
    if isinstance(node, ast.JoinedStr):
        parts = [_shown(value.value if isinstance(value, ast.FormattedValue) else value) for value in node.values]
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) and _is_text(node):
        parts = [_shown(node.left), _shown(node.right)]
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and _is_text(node):
        return _shown(node.left)
    elif isinstance(node, ast.IfExp) and _is_text(node):
        one, other = _shown(node.body), _shown(node.orelse)
        return "[" + one[0] + " | " + other[0] + "]", one[1] + other[1]
    else:
        name = node
        while isinstance(name, ast.Attribute):
            name = name.value
        return ("{" + ast.unparse(node) + "}" if isinstance(name, ast.Name) else "{…}"), 0
    return "".join(part[0] for part in parts), sum(part[1] for part in parts)


def _top(node, parents):
    """The whole expression a string constant is a piece of."""
    import ast

    while True:
        parent = parents.get(id(node))
        if isinstance(parent, ast.BinOp) and (isinstance(parent.op, ast.Add)
                                              or isinstance(parent.op, ast.Mod) and parent.left is node):
            node = parent
        elif isinstance(parent, (ast.JoinedStr, ast.FormattedValue)):
            node = parent
        elif isinstance(parent, ast.IfExp) and node is not parent.test and isinstance(
                parents.get(id(parent)), (ast.BinOp, ast.JoinedStr, ast.FormattedValue)):
            node = parent
        else:
            return node


def _place(node, parents):
    """(what the text stands in, innermost first; the constant or function it belongs to; its dictionary key).

    The name is the chain of functions and classes around the text, outermost first; at the top of a module
    it is the name the text is assigned to."""
    import ast

    chain, scope, target, key = [], [], None, None
    child, current = node, parents.get(id(node))
    while current is not None:
        if isinstance(current, ast.Call):
            called = ast.unparse(current.func)
            if child in current.args:
                chain.append("arg" + str(current.args.index(child)) + ":" + called)
            for keyword in current.keywords:
                if keyword is child:
                    chain.append("kw:" + str(keyword.arg) + ":" + called)
        elif isinstance(current, ast.Dict):
            for name, value in zip(current.keys, current.values):
                if value is child:
                    named = name.value if isinstance(name, ast.Constant) and isinstance(name.value, str) else None
                    chain.append("key:" + (named if named is not None else "?"))
                    key = named if key is None else key
                if name is child:
                    chain.append("a key")
        elif isinstance(current, ast.Raise):
            chain.append("raise")
        elif isinstance(current, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = current.targets if isinstance(current, ast.Assign) else [current.target]
            target = ast.unparse(targets[0])
            chain.append("assign:" + target)
        elif isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope.append(current.name)
            target = None
        child, current = current, parents.get(id(current))
    return chain, (".".join(reversed(scope)) if scope else target or "<module>"), key


def _python(file, source):
    """The texts of one Python file, in the order they stand in it."""
    import ast
    import inspect

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return
    parents, documented, constants, pending = {}, {}, [], [tree]
    while pending:
        node = pending.pop()
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node
            pending.append(child)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                constants.append(node)
        elif isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                documented[id(first.value)] = node
    seen = set()
    for node in sorted(constants, key=lambda constant: (constant.lineno, constant.col_offset)):
        top = _top(node, parents)
        if id(top) in seen:
            continue
        seen.add(id(top))
        owner = documented.get(id(top))
        if owner is not None:
            # A docstring is developer documentation; an MCP tool's is the description its host reads.
            if file == "mcp_server.py" and any(
                    ast.unparse(item).startswith("server.tool") for item in getattr(owner, "decorator_list", [])):
                text = inspect.cleandoc(top.value)
                yield {"file": file, "line": top.lineno, "column": top.col_offset, "name": owner.name, "key": None,
                       "text": text, "characters": len(text), "context": ("a tool's docstring",)}
            continue
        text, characters = _shown(top)
        if characters < SHORT:
            continue
        chain, name, key = _place(top, parents)
        yield {"file": file, "line": top.lineno, "column": top.col_offset, "name": name, "key": key, "text": text,
               "characters": characters, "context": tuple(chain)}


def _json_texts(file, source):
    """The strings of ``MIN`` characters of one JSON file: its name is the path of keys to it, its key the last."""
    try:
        data = json.loads(source)
    except ValueError:
        return
    lines = source.split("\n")

    def walk(value, path):
        if isinstance(value, dict):
            for name, item in value.items():
                yield from walk(item, path + [str(name)])
        elif isinstance(value, list):
            for item in value:
                yield from walk(item, path)
        elif isinstance(value, str) and len(value) >= MIN:
            written = json.dumps(value, ensure_ascii=False)[1:-1]
            line = next((number for number, held in enumerate(lines, 1) if written[:60] in held), 1)
            yield {"file": file, "line": line, "column": 0, "name": ".".join(path[:-1]) or "<file>",
                   "key": path[-1] if path else None, "text": value, "characters": len(value), "context": ("data",)}

    yield from walk(data, [])


def scan(sources):
    """(the texts of these (file, source) pairs, file -> its source)."""
    found, whole = [], {}
    for file, source in sources:
        whole[file] = source
        found.extend(_python(file, source) if file.endswith(".py") else _json_texts(file, source))
    return found, whole


def _scanned():
    global _SCANNED
    if _SCANNED is None:
        _SCANNED = scan(_sources())
    return _SCANNED


def _by_syntax(unit):
    """(kind, readers) by what the text syntactically is, or None. Every rule here is one a new text passes
    unseen, so each names exactly the calls it is about."""
    file, chain = unit["file"], unit["context"]
    if chain == ("a tool's docstring",):
        return "tool description", ("host",)
    if file == "prompt_views.py":
        return "people", ()  # the titles and places of the views of docs/prompts.md
    if any(item.startswith(("arg0:re.", "arg1:re.")) for item in chain) or not any(map(str.isspace, unit["text"])):
        return "code", ()  # a pattern; a name without a space in it (an entry's id, a path, an address)
    calls = [item.split(":", 1)[1] for item in chain if item.startswith("arg")]
    for called in calls:
        last = called.rpartition(".")[2]
        if last == "Refused" and file.startswith("job_tools/"):
            # A job tool's refusal is journaled and returned as the reason of a blocked call (job_tools.Refused).
            return "refusal", ("controller", "host")
        if last.endswith(_ERRORS):
            return "error", ()
    if "raise" in chain:
        return "error", ()
    if file.startswith("job_tools/") and "arg2:tool" in chain:
        # The job tool catalog; a controller is not sent the summaries (its guide says what each tool does).
        return "job-tool summary", ("host",)
    for item in chain:
        if item.startswith(("kw:help:", "kw:description:", "kw:epilog:")) and (
                item.split(":", 2)[2].rpartition(".")[2] in _COMMAND_LINE):
            return "people", ()  # command-line help
    for called in calls:
        last = called.rpartition(".")[2]
        if last in ("_event", "_with_event") or last == "_note" and file == "execution.py":
            return "status", ()  # an event of a job's record (execution._event and what calls it)
    return None


def _parsed(declaration):
    """A declaration's (kind, readers): "status", or "author feedback", "controller,host refusal", "unknown note"."""
    if declaration in UNLISTED:
        return declaration, ()
    readers, _, kind = declaration.partition(" ")
    return kind, () if readers == UNKNOWN else tuple(readers.split(","))


def _by_first_words(unit, table):
    """(the declaration, its key) of a text that is declared by its place and its first words, or (None, None).

    Such a declaration speaks of one text, so it is asked before what the text syntactically is: an
    exception's message that the code catches and hands to an agent is declared this way. A value the code
    puts in counts as a value whatever it is called, so that renaming a variable breaks no declaration."""
    name, text = unit["name"], None
    while True:
        for key, declaration in table.items():
            if key.startswith(name + "|"):
                text = _VALUE.sub("{}", unit["text"]) if text is None else text
                if text.startswith(_VALUE.sub("{}", key[len(name) + 1:])):
                    return declaration, key
        if "." not in name:
            return None, None
        name = name.rpartition(".")[0]


def _by_place(unit, table):
    """(the declaration, its key) of the place a text stands in: the place with the text's dictionary key, the
    place, a place around it, at last the file's own ("*"); or (None, None)."""
    name = unit["name"]
    while True:
        if unit["key"] is not None and name + ":" + unit["key"] in table:
            return table[name + ":" + unit["key"]], name + ":" + unit["key"]
        if name in table:
            return table[name], name
        if "." not in name:
            break
        name = name.rpartition(".")[0]
    return (table["*"], "*") if "*" in table else (None, None)


def classify(found, whole, readers):
    """(every text with its kind, readers and the rule that decided; the declarations that list or decide no
    text, each as (file, place, declaration)).

    ``found`` and ``whole`` are what ``scan`` returns, ``readers`` a table like prompt_text_readers.READERS."""
    rows, used = [], set()
    for unit in found:
        table = readers.get(unit["file"], {})
        declaration, key = _by_first_words(unit, table)
        decided, rule = None, "what it is"
        if declaration is None and unit["file"].endswith(".py"):
            decided = _by_syntax(unit)
        if declaration is None and decided is None:
            declaration, key = _by_place(unit, table)
        if declaration is not None:
            decided, rule = _parsed(declaration), "declared: " + unit["file"] + " " + key
        if unit["characters"] < MIN and not (decided is not None and decided[0] in LISTED and " " in unit["text"]
                                             and "a key" not in unit["context"]):
            continue  # a short string is looked at only as words that a rule lists for a reader
        if declaration is not None:
            used.add((unit["file"], key))  # only now: a row that names a reader and lists no text is a problem
        rows.append({**{name: unit[name] for name in ("file", "line", "column", "name", "key", "text", "characters")},
                     "kind": decided[0] if decided else None, "roles": decided[1] if decided else (), "rule": rule})
    for file, table in readers.items():
        if "<source>" in table and file in whole:
            # A module whose own source is handed to an agent as a program.
            kind, roles = _parsed(table["<source>"])
            rows.append({"file": file, "line": 1, "column": -1, "name": "<source>", "key": None, "text": whole[file],
                         "characters": len(whole[file]), "kind": kind, "roles": roles,
                         "rule": "declared: " + file + " <source>"})
            used.add((file, "<source>"))
    unused = sorted((file, key, declaration) for file, table in readers.items() for key, declaration in table.items()
                    if (file, key) not in used)
    rows.sort(key=lambda row: (row["file"], row["line"], row["column"]))  # the same under every Python version
    return rows, unused


def _classified():
    """The package's texts, classified once for the scan and the table as they are (a test puts others in)."""
    global _CLASSIFIED
    from .prompt_text_readers import READERS

    scanned = _scanned()
    if _CLASSIFIED is None or _CLASSIFIED[0] is not scanned or _CLASSIFIED[1] != READERS:
        _CLASSIFIED = (scanned, {file: dict(table) for file, table in READERS.items()}, classify(*scanned, READERS))
    return _CLASSIFIED[2]


def every():
    """Every text of the package's code with its kind (None: undeclared), readers and rule; the caller's copy."""
    return [dict(row) for row in _classified()[0]]


def texts(role=None):
    """The listed texts, by file and line: all, one role's, or (``UNKNOWN``) those whose reader is not known."""
    from .prompts import ROLES

    if role not in (None, UNKNOWN, *ROLES):
        raise ValueError("No such role: " + str(role) + " (the roles are " + ", ".join(ROLES) + ")")
    return [row for row in every() if row["kind"] in LISTED
            and (role is None or (not row["roles"] if role == UNKNOWN else role in row["roles"]))]


def problems(classified=None):
    """What is wrong with the list, as sentences; empty when nothing is."""
    from .prompts import ROLES

    rows, unused = classified or _classified()
    found = []
    for row in rows:
        if row["kind"] is None:
            found.append("A text of " + str(row["characters"]) + " characters has no declared reader: " + row["file"]
                         + " line " + str(row["line"]) + " in " + row["name"]
                         + (" under the key " + row["key"] if row["key"] else "") + " (" + first_sentence(row["text"], 60)
                         + "). Say in src/nanolize/prompt_text_readers.py who reads it")
        elif row["kind"] not in LISTED + UNLISTED or set(row["roles"]) - set(ROLES):
            found.append("The declaration of " + row["rule"].partition(": ")[2] + " in src/nanolize/prompt_text_readers.py "
                         "names no kind or no role of the list (" + row["file"] + " line " + str(row["line"]) + ")")
    return found + [_unmatched(file, key, declaration, rows) for file, key, declaration in unused]


def _unmatched(file, key, declaration, rows):
    """What is said of a declaration that matches no text any more.

    A row of a kind that is listed for nobody is dropped. A row that listed a text for a reader is not: a text
    that was reworded, put under another key or into another function is still handed to that reader, and
    without its row it would be taken for what it looks like (an exception's message) and leave every list.
    So the sentence names the texts that stand where the row's text stood, and says that the row follows it."""
    said = "The declaration of " + file + " " + key + " in src/nanolize/prompt_text_readers.py"
    if _parsed(declaration)[0] not in LISTED:
        return said + " (" + declaration + ") matches no text any more: drop this row"
    name, _, words = key.partition("|")
    name, _, under = name.partition(":")
    near = [row for row in rows if row["file"] == file and (row["name"] == name or row["name"].startswith(name + "."))
            and "|" not in row["rule"] and not (under and row["key"] == under)]
    wanted = set(re.findall(r"\w+", words.casefold()))
    shared = {id(row): len(wanted & set(re.findall(r"\w+", row["text"][:len(words) + 80].casefold()))) for row in near}
    near = sorted((row for row in near if shared[id(row)] or not wanted), key=lambda row: -shared[id(row)])[:3]
    return (said + " (" + declaration + ") matches no text any more. If its text still stands in the code, under "
            "other words, another key or another name, it is still handed to its reader: "
            + "".join("line " + str(row["line"]) + (" under the key " + row["key"] if row["key"] else "") + " reads \""
                      + first_sentence(row["text"], 60) + "\" and is taken for " + (row["kind"] or "a text nobody declared")
                      + "; " for row in near)
            + "change the row so that it matches the text again. Drop the row only if the text left the code (it is "
            "an entry of the catalog now, or nothing says it any more)")


def place(row):
    """Where a text lives, without its line: the file and the constant or function, with its key."""
    return row["file"] + " " + row["name"] + ("[" + row["key"] + "]" if row["key"] else "")


def first_sentence(text, limit=160):
    """A text's first sentence on one line (with the next where the first is a few words), cut at ``limit``
    characters."""
    line = " ".join(text.split())
    found = re.match(r".{19,}?[.!?](?=\s|$)", line)
    sentence = found.group(0) if found else line
    return sentence if len(sentence) <= limit else sentence[:limit - 1].rstrip() + "…"


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digests():
    """role -> {"texts": how many, "sha256": of the role's list}: every listed text of the role with its place,
    kind and bytes, ordered by these and without a line number, so that code moving around a text changes nothing."""
    from .prompts import ROLES

    pinned = {}
    for role in (*ROLES, UNKNOWN):
        mine = texts(role)
        if mine:
            pinned[role] = {"texts": len(mine), "sha256": digest(json.dumps(
                sorted([place(row), row["kind"], row["text"]] for row in mine), ensure_ascii=False))}
    return pinned


def entry_digests():
    """role -> {"entries": how many, "sha256": of their ids and texts in the catalog's order} for the entries of
    the catalog each role reads, and the same under ``all`` for every entry.

    A view renders an entry where its sample reaches it, and some entries stand in no view; this pins the
    bytes of every entry whatever renders it. Which entry changed, the difference of prompts.json says."""
    from . import prompts

    pinned = {}
    for role in (*prompts.ROLES, "all"):
        mine = [[key, entry["text"]] for key, entry in prompts.entries().items() if role in ("all", *entry["roles"])]
        if mine:
            pinned[role] = {"entries": len(mine), "sha256": digest(json.dumps(mine, ensure_ascii=False))}
    return pinned


def entries_outside(role, views):
    """(id, entry) for the entries of the catalog ``role`` reads that ``views`` (the role's, as
    prompt_views.views makes them) do not hold whole.

    A view renders an entry where its sample reaches it. A text that is read in another case (the reason of
    one refusal, the note on one field of a feedback file) stands in no view, and a text that moved from
    the code into the catalog is such a text until a view renders it: listed here, a role is still shown
    everything it can be told. An entry counts as held when every stretch of its text between its slots and
    line breaks stands in a view, as written or as a JSON string holds it; stretches of a few characters
    are not asked for unless the entry has no other."""
    from . import prompts

    held = "\n".join(view["text"] for view in views)
    outside = []
    for key, entry in prompts.entries().items():
        if role not in entry["roles"]:
            continue
        stretches = [part.strip() for part in re.split(r"\$\{[A-Za-z0-9_]+\}|\n", entry["text"]) if part.strip()]
        asked = [part for part in stretches if len(part) >= 12] or stretches[:1]
        if not all(any(form in held for form in (part, json.dumps(part, ensure_ascii=False)[1:-1], json.dumps(part)[1:-1]))
                   for part in asked):
            outside.append((key, entry))
    return outside


def _hits(text, wanted, program=False):
    """(the line of ``text`` on which the phrase begins, the sentence that holds it) for every sentence of the
    text that holds ``wanted``, a phrase in small letters with single spaces.

    A reader sees the words of a text in a row whatever line break its source puts between them (a tool's
    description and a skill are wrapped), so the phrase is looked for with every run of white space as one
    space, and a sentence ends at a full stop or at an empty line. In a ``program`` the comment signs at the
    start of a line are white space too."""
    if program:
        text = re.sub(r"(?m)^([ \t]*)(#+)", lambda found: found.group(1) + " " * len(found.group(2)), text)
    if wanted not in " ".join(text.split()).casefold():
        return
    flat, lines, ends, line, breaks, gap = [], [], [], 1, 0, False
    for character in text:
        if character.isspace():
            gap, line, breaks = True, line + (character == "\n"), breaks + (character == "\n")
            continue
        if gap and flat:
            if breaks > 1 or flat[-1] in ".!?":
                ends.append(len(flat))  # the space after a sentence
            flat.append(" ")
            lines.append(line)
        gap, breaks = False, 0
        flat.append(character)
        lines.append(line)
    folded, at = [], []  # the same in small letters, and where each of its characters stands in ``flat``
    for index, character in enumerate(flat):
        for piece in character.casefold():
            folded.append(piece)
            at.append(index)
    folded, flat, told, start = "".join(folded), "".join(flat), set(), 0
    while True:
        start = folded.find(wanted, start)
        if start < 0:
            return
        first, last = at[start], at[start + len(wanted) - 1]
        begin = max((end + 1 for end in ends if end < first), default=0)
        end = min((end for end in ends if end > last), default=len(flat))
        start += 1
        if (begin, program and lines[first]) in told:
            continue  # one line for a sentence, however often it holds the phrase; in a program one for each line
        told.add((begin, program and lines[first]))
        if end - begin <= 400:
            yield lines[first], flat[begin:end]
        else:
            before, after = max(begin, first - 160), min(end, last + 161)
            yield lines[first], ("…" if before > begin else "") + flat[before:after] + ("…" if after < end else "")


def search(word, everything=False, skills=None):
    """Where ``word`` stands (letter case and line breaks aside), as ``{"reader", "place", "sentence"}``: in the
    catalog's entries and policy requirements, in the listed texts of the code (with ``everything`` also in
    those that are not listed, under their kind) and in the Markdown and YAML files below ``skills`` (a
    directory, or None)."""
    from . import prompts

    wanted = " ".join(word.split()).casefold()
    if not wanted:
        raise ValueError("Give a word or a phrase to look for")
    found = []

    def take(reader, where, text, line=None, rest="", program=False):
        for number, sentence in _hits(text, wanted, program):
            found.append({"reader": reader, "place": where + (":" + str(line + number - 1) if line else "") + rest,
                          "sentence": sentence})

    for key, entry in prompts.entries().items():
        take(", ".join(entry["roles"]), "prompts.json " + key, entry["text"])
    for item in prompts.policy().get("requirements", []):
        take("author", "prompts.json policy " + item["id"], item["requirement"])
    for row in every():
        if row["kind"] in LISTED or everything:
            reader = ", ".join(row["roles"]) or ("reader unknown" if row["kind"] in LISTED else "not listed")
            rest = " " + row["name"] + ("[" + row["key"] + "]" if row["key"] else "") + " (" + str(
                row["kind"] or "undeclared") + ")"
            if row["name"] == "<source>" or row["kind"] == "tool description":
                # Its lines are the file's: the line the phrase begins on.
                take(reader, row["file"], row["text"], row["line"], rest, program=row["name"] == "<source>")
            else:
                take(reader, row["file"] + ":" + str(row["line"]), row["text"], rest=rest,
                     program=row["kind"] == "program")
    if skills is not None:
        for path in sorted(item for item in skills.rglob("*") if item.suffix in (".md", ".yaml", ".yml")):
            take("host", "skills/" + path.relative_to(skills).as_posix(), path.read_text(encoding="utf-8"), line=1)
    return found


def skills_directory():
    """The skills beside this package where it runs from a checkout (the wheel does not carry them), or None."""
    from importlib.resources import files
    from pathlib import Path

    try:
        found = Path(str(files(__package__))).resolve().parents[1] / "skills"
    except (OSError, IndexError):
        return None
    return found if found.is_dir() and (found.parent / "src").is_dir() else None
