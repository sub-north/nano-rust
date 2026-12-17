# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Quality signals the token total hides: what the tokens are, what is documented, what was rewritten.

The size metric counts every character of a counted file, so deleting comments and docstrings
lowers it as much as simplifying code does. These read-only measurements separate the two and
add two facts a reviewer asks first: how much of the public surface is documented, and how much
of the candidate is the original line for line. They are numbers only (no names, no text) and
decide nothing. They are owner-side: the rewrite share compares with the original, so it is kept
in the measurement record and never sent to an agent.

original_overlap is the exception an owner can turn on (the job setting ``original_overlap``): a
finer comparison of what an author wrote with the original, function by function, whose counts
and the author's own names the agents are told and a save is refused by (see original_overlap.py).
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from collections import Counter
from pathlib import Path

DATA_LITERAL_TOKENS = 2000  # a top-level literal container at least this large is data, not logic
MIN_LINE = 8                # shorter lines ("else:", "}", "pass") say nothing about a rewrite


_LINE_END = re.compile(r"\r\n|\r|\n")


def _tokens(encoder, text):
    return len(encoder.encode_ordinary(text)) if text else 0


def _read(path):
    """A counted file's text as code_size decodes it: the encoding cookie for Python, else UTF-8."""
    data = Path(path).read_bytes()
    encoding = tokenize.detect_encoding(io.BytesIO(data).readline)[0] if str(path).endswith((".py", ".pyi")) else "utf-8"
    return data.decode(encoding)


def _literal(node):
    """Whether an expression is a container of constants (nested), i.e. a data table."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_literal(item) for item in node.elts)
    if isinstance(node, ast.Dict):
        return all(key is not None and _literal(key) and _literal(value) for key, value in zip(node.keys, node.values))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _literal(node.operand)
    return False


def plain_data(tree):
    """Whether a module is data and nothing else: a docstring, ``from __future__`` imports and
    literals (_literal) assigned to plain names. Such a file holds no code a candidate has to fit:
    it imports nothing, defines no function or class and calls nothing, so it can stand in a
    candidate unchanged without anyone having read it (graph_contract._carried_data)."""
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue  # a docstring, or a string that stands alone
        if isinstance(node, ast.ImportFrom) and node.module == "__future__" and not node.level:
            continue
        if (isinstance(node, ast.Assign) and all(isinstance(target, ast.Name) for target in node.targets)
                and _literal(node.value)):
            continue
        if (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None
                and _literal(node.value) and not any(isinstance(part, ast.Call) for part in ast.walk(node.annotation))):
            continue
        return False
    return True


def _span(lines, node):
    """The source text of ``node`` from ``lines`` (already without comments)."""
    first, last = node.lineno - 1, node.end_lineno - 1
    if first == last:
        return lines[first].encode()[node.col_offset:node.end_col_offset].decode(errors="ignore")
    head = lines[first].encode()[node.col_offset:].decode(errors="ignore")
    tail = lines[last].encode()[:node.end_col_offset].decode(errors="ignore")
    return "\n".join([head, *lines[first + 1:last], tail])


def _blank(lines, node):
    """``lines`` with the characters of ``node`` removed (other code on its lines stays)."""
    first, last = node.lineno - 1, node.end_lineno - 1
    start = lines[first].encode()[:node.col_offset].decode(errors="ignore")
    end = lines[last].encode()[node.end_col_offset:].decode(errors="ignore")
    lines[first:last + 1] = [start + end] + [""] * (last - first)


def _public(tree):
    """Documented and total public definitions, as python_analysis exposes names: ``__all__`` when the
    module states it, else no leading underscore; methods of public classes; nothing nested in a function."""
    exports = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
                exports = set(value)
    total = documented = 0
    def visit(nodes, top):
        nonlocal total, documented
        for node in nodes:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            exposed = node.name in exports if top and exports is not None else not node.name.startswith("_")
            if not exposed:
                continue
            total += 1
            documented += ast.get_docstring(node, clean=False) is not None
            if isinstance(node, ast.ClassDef):
                visit(node.body, False)
    visit(tree.body, True)
    return total, documented


def python_composition(text, encoder):
    """Tokens of one Python file by kind; None when it does not parse (with this interpreter's grammar).

    Code is what stays when comments, docstrings and blank lines are taken out, so two files that
    differ only in documentation have the same code tokens. The kinds are measured separately and
    need not add up exactly to the file's total, because token boundaries move when text is removed.
    """
    try:
        tree = ast.parse(text)
        # Lines as the parser counts them: ended by \n, \r\n or \r and by nothing else. str.splitlines
        # also splits at a form feed, a line separator inside a string and the like, after which every
        # position the parser reports points into the wrong line.
        comments = [token for token in tokenize.generate_tokens(io.StringIO(text, newline="").readline)
                    if token.type == tokenize.COMMENT]
        lines = _LINE_END.split(text)
        for token in comments:  # a comment runs to the end of its line
            row, column = token.start
            if not lines[row - 1][column:].startswith("#"):
                return None  # the two readings of the file disagree: say nothing rather than something wrong
            lines[row - 1] = lines[row - 1][:column]
    except (SyntaxError, ValueError, tokenize.TokenError, RecursionError, IndexError):
        return None
    docstrings = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.append(first)
    docstring_tokens = sum(_tokens(encoder, _span(lines, node)) for node in docstrings)
    data_tokens = sum(count for count in (
        _tokens(encoder, _span(lines, node)) for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, (ast.List, ast.Tuple, ast.Set, ast.Dict))
        and _literal(node.value)) if count >= DATA_LITERAL_TOKENS)
    for node in sorted(docstrings, key=lambda item: item.lineno, reverse=True):  # bottom up: line numbers stay valid
        _blank(lines, node)
    code = "\n".join(line.rstrip() for line in lines if line.strip())
    public, documented = _public(tree)
    return {"tokens": _tokens(encoder, text), "comment_tokens": sum(_tokens(encoder, token.string) for token in comments),
            "docstring_tokens": docstring_tokens, "data_literal_tokens": data_tokens,
            "code_tokens": max(_tokens(encoder, code) - data_tokens, 0), "public_definitions": public, "documented": documented}


def _lines(text):
    """The lines a rewrite share compares: stripped, MIN_LINE characters or more, with their counts."""
    return Counter(line.strip() for line in text.splitlines() if len(line.strip()) >= MIN_LINE)


def _same(after, before):
    """(weight, unchanged weight) of the lines ``after`` against the original's ``before`` (both
    _lines): each line weighs its length, and a line is unchanged as often as the original has it.
    The order of the lines does not matter, so moving code around inside a file changes nothing."""
    return (sum(len(line) * count for line, count in after.items()),
            sum(len(line) * count for line, count in (after & before).items()))


DATA_SHARE = 0.5     # a Python file at least this much literal data is a data table: its lines are the data's
# A Python file at least this much literal data is carried by contract-propose without being asked
# (graph_contract.convert), when it is also data and nothing else (plain_data). Higher than
# DATA_SHARE: a carried file is not rewritten at all, so a file that is half code would have that
# half copied from the original as it stands.
DATA_CARRY_SHARE = 0.9
MIN_FUNCTION = 5     # a function with fewer compared lines is not judged by itself (its lines count in the total)
MODULE = "<module>"  # the unit of a Python file's lines outside every function
FILE = "<file>"      # the unit of a file that is compared as a whole (not Python, or Python that does not parse)
# Lines an interface dictates, which a rewrite has to repeat: declarations, decorators and imports.
DICTATED = ("def ", "async def ", "class ", "import ", "from ", "@", "#include")


# A constructor's lines that its signature dictates as well: storing a parameter under its name, and
# calling the base class's constructor.
_STORED = re.compile(r"self\.(\w+)=\1\Z|super\(\)\.__init__\(")


def _key(line):
    """A line as it is compared: without any whitespace or closing semicolon; None for a dictated
    or too short line."""
    stripped = line.strip().rstrip(";").rstrip()
    if not stripped or stripped.startswith(DICTATED):
        return None
    key = "".join(stripped.split())
    return None if len(key) < MIN_LINE or _STORED.match(key) else key


def _python_units(text, constants=()):
    """The compared lines of a Python file by unit: each function and method under its qualified
    name (Class.method; a nested function belongs to the one around it) and MODULE for the rest.
    Comments, docstrings, signatures and the DICTATED lines are left out, and so are the lines of
    a plain assignment at the module's top level that binds one name to a string literal whose
    value is one of ``constants`` (digests: docstring_examples.value_digest). None when the file
    does not parse."""
    try:
        tree = ast.parse(text)
        lines = _LINE_END.split(text)
        for token in tokenize.generate_tokens(io.StringIO(text, newline="").readline):
            if token.type == tokenize.COMMENT:
                row, column = token.start
                if not lines[row - 1][column:].startswith("#"):
                    return None
                lines[row - 1] = lines[row - 1][:column]
    except (SyntaxError, ValueError, tokenize.TokenError, RecursionError, IndexError, MemoryError):
        return None
    owner, skipped = [MODULE] * len(lines), set()

    def docstring(node):
        first = node.body[0] if getattr(node, "body", None) else None
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            skipped.update(range(first.lineno - 1, first.end_lineno))

    def visit(nodes, prefix):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                skipped.update(range(node.lineno - 1, node.body[0].lineno - 1))  # the signature
                for index in range(node.body[0].lineno - 1, node.end_lineno):
                    owner[index] = prefix + node.name
                docstring(node)
            elif isinstance(node, ast.ClassDef):
                skipped.update(range(node.lineno - 1, node.body[0].lineno - 1))
                docstring(node)
                visit(node.body, prefix + node.name + ".")
    docstring(tree)
    for node in tree.body if constants else ():
        target = (node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1
                  else node.target if isinstance(node, ast.AnnAssign) else None)
        if (isinstance(target, ast.Name) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
                and _value_digest(node.value.value) in constants):
            skipped.update(range(node.lineno - 1, node.end_lineno))  # copied as told: left out like a docstring
    visit(tree.body, "")
    units = {}
    for index, line in enumerate(lines):
        key = None if index in skipped else _key(line)
        if key is not None:
            units.setdefault(owner[index], Counter())[key] += 1
    return units


def _value_digest(text):
    from .docstring_examples import value_digest
    return value_digest(text)


def _units(path, constants=()):
    """A source file's compared lines by unit: _python_units, or the whole file as FILE."""
    text = _read(path)
    units = _python_units(text, constants) if str(path).endswith(".py") else None
    if units is None:
        found = Counter(key for key in map(_key, text.splitlines()) if key is not None and not key.startswith("//"))
        units = {FILE: found} if found else {}
    return text, units


POOL_LINE = 20       # a line is the original's by the pool alone only when it is this long: shorter ones are idioms
_POOLS = {}          # (original root, its source files and digests) -> every compared line of the original


def _pool(original_root, counted):
    """Every compared line of the original's source files, with its count: what a function without
    a twin of its name is compared with. Built once per original in a process (the inventory's
    digests say which original it is)."""
    sources = sorted((name, entry.get("sha256")) for name, entry in counted.items() if entry.get("category") == "source")
    key = (str(Path(original_root).resolve()), tuple(sources))
    if key not in _POOLS:
        if len(_POOLS) >= 4:
            _POOLS.clear()
        pool = Counter()
        for name, _ in sources:
            try:
                for lines in _units(Path(original_root) / name)[1].values():
                    pool.update(lines)
            except Exception:  # a file of the original no reader or parser gets through adds nothing
                continue
        _POOLS[key] = pool
    return _POOLS[key]


def original_overlap(root, names, original_root, counted, encoder, *, exempt=(), constants=()):
    """How much of the generated source files ``names`` in ``root`` is the original line for line,
    function by function, and how much of their Python is comments and docstrings.

    A generated file is compared when it is source by its suffix and is not named by ``exempt``
    (shell patterns over the relative path); of a data table (DATA_SHARE of its tokens are
    top-level literal containers) only the functions are. A function is compared with the
    original's function of the same name in the file at the same path, and with every source
    line of the original, wherever it stands (so a function that is new, renamed, moved or
    inlined into another is still found); the larger count holds. Among all lines of the original
    a line counts only when it has POOL_LINE characters or more, so that short idioms any code
    shares do not. The same holds for a file's lines outside its functions. Lines are compared without whitespace and in any order; comments, docstrings,
    signatures, decorators and imports are not compared, nor are lines of fewer than MIN_LINE
    characters. ``counted`` is the original's size inventory: only its source files are compared
    with. ``constants`` are the digests of the values of the string constants the author was told
    to copy unchanged (the baseline's docstrings_read_at_run_time): the lines of a plain
    assignment at a generated file's top level that binds a name to a string literal of such a
    value are left out like a docstring's. A literal of any other value is compared, whatever
    its name, so nothing but the copied text is left out.

    Returns ``units`` (path -> unit -> [lines, lines the original has]), ``python`` (path ->
    [tokens, comment and docstring tokens]) and ``exempt_files``. Counts and the author's own
    paths and function names only: no line of the original is returned. A file that cannot be
    read or parsed is compared as far as it can be and never stops the others.
    """
    from fnmatch import fnmatchcase
    from .repository import SOURCE_SUFFIXES
    root, original_root = Path(root), Path(original_root)
    units, python, skipped, pool = {}, {}, 0, None
    for name in sorted(set(names)):
        if Path(name).suffix.lower() not in SOURCE_SUFFIXES:
            continue  # configuration and data: their lines are the settings themselves
        if any(fnmatchcase(name, pattern) for pattern in exempt):
            skipped += 1
            continue
        try:
            text, mine = _units(root / name, constants)
            parts = python_composition(text, encoder) if name.endswith(".py") else None
        except Exception:  # a file no reader or parser gets through says nothing; the others are still compared
            continue
        if parts is not None and parts["tokens"] and parts["data_literal_tokens"] >= DATA_SHARE * parts["tokens"]:
            mine.pop(MODULE, None)  # a data table: its lines outside functions are the data's; its functions are code
            if not mine:
                skipped += 1
                continue
        if parts is not None:
            python[name] = [parts["tokens"], parts["comment_tokens"] + parts["docstring_tokens"]]
        theirs, twin = {}, original_root / name
        if (counted.get(name) or {}).get("category") == "source" and twin.is_file() and not twin.is_symlink():
            try:
                theirs = _units(twin)[1]
            except Exception:
                theirs = {}
        found = {}
        for unit, lines in mine.items():
            if pool is None:
                pool = _pool(original_root, counted)
            # With its twin, and with the original as a whole: whichever finds more of its lines.
            same = sum(min(count, pool[line]) for line, count in lines.items() if len(line) >= POOL_LINE)
            if unit in theirs:
                same = max(same, sum((lines & theirs[unit]).values()))
            found[unit] = [sum(lines.values()), same]
        if found:
            units[name] = found
    return {"units": units, "python": python, "exempt_files": skipped}


def overlap_summary(found, names=None, function_limit=None, function_lines=MIN_FUNCTION):
    """Totals of an original_overlap measurement, for all its files or those in ``names``: the
    exact ``share`` (0 to 1; None when nothing was compared) of compared lines the original has,
    the ``compared_lines``, the ``documentation_percent`` of the Python files and ``functions``,
    the functions of ``function_lines`` compared lines or more as (path, name, lines, lines the
    original has), most repeated lines first; with ``function_limit`` (a percentage) only those
    above it."""
    wanted = None if names is None else set(names)
    lines = same = tokens = documentation = 0
    functions = []
    for name, units in found["units"].items():
        if wanted is not None and name not in wanted:
            continue
        for unit, (count, repeated) in units.items():
            lines, same = lines + count, same + repeated
            if unit not in (MODULE, FILE) and count >= function_lines and (
                    function_limit is None or 100 * repeated > function_limit * count):
                functions.append((name, unit, count, repeated))
    for name, (count, documented) in found["python"].items():
        if wanted is None or name in wanted:
            tokens, documentation = tokens + count, documentation + documented
    functions.sort(key=lambda item: (-item[3], item[0], item[1]))
    return {"share": same / lines if lines else None, "compared_lines": lines, "functions": functions,
            "documentation_percent": round(100 * documentation / tokens) if tokens else None}


def repeated_functions(found, names=None, function_lines=MIN_FUNCTION):
    """The functions of ``function_lines`` compared lines or more that repeat any line of the
    original, as overlap_summary lists them: the most repeated lines first."""
    return [item for item in overlap_summary(found, names, None, function_lines)["functions"] if item[3]]


def measure_quality(root, inventory, encoder, original_root=None):
    """Composition, documentation and (with the original) rewrite share of the counted files in ``root``.

    ``inventory`` is a size measurement's inventory, so these are the files the size total counts.
    """
    root = Path(root)
    python = Counter()
    other = unparsed = same_files = weight = unchanged = 0
    for name, entry in sorted(inventory.items()):
        try:
            text = _read(root / name)
        except (OSError, UnicodeError, SyntaxError, LookupError):
            other += entry["tokens"]
            continue
        parts = python_composition(text, encoder) if name.endswith(".py") else None
        if parts is None:
            other += entry["tokens"]
            unparsed += name.endswith(".py")
        else:
            python.update(parts)
            python["files"] += 1
        twin = None if original_root is None else Path(original_root) / name
        if twin is not None and twin.is_file():
            try:
                before = _lines(_read(twin))
            except (OSError, UnicodeError, SyntaxError, LookupError):
                continue
            total, same = _same(_lines(text), before)
            same_files += 1
            weight += total
            unchanged += same
    result = {
        "composition": {"python_files": python["files"], "python_code_tokens": python["code_tokens"],
                        "python_comment_tokens": python["comment_tokens"], "python_docstring_tokens": python["docstring_tokens"],
                        "python_data_literal_tokens": python["data_literal_tokens"], "other_tokens": other,
                        "code_tokens": python["code_tokens"] + other, "unparsed_python_files": unparsed},
        "documentation": {"public_definitions": python["public_definitions"], "documented": python["documented"],
                          "documented_percent": round(100 * python["documented"] / python["public_definitions"], 1)
                          if python["public_definitions"] else None},
    }
    if original_root is not None:
        # Weighted by line length over lines of MIN_LINE characters or more; files that moved are not compared.
        result["rewrite"] = {"files_at_an_original_path": same_files,
                             "unchanged_percent": round(100 * unchanged / weight, 1) if weight else None}
    return result


def delivery_record(original_root, original, delivered_root, delivered, encoder):
    """What an owner reads beside the size total of a delivered candidate: what the tokens of the
    original and of the delivery are (code, comments, docstrings, literal data), how much of each
    public surface is documented, and how much of the delivery is the original line for line.

    ``original`` and ``delivered`` are size measurements. ``undocumented_retained_percent`` is the
    retained share with Python comments and docstrings left out of both sides: the size change
    that is not documentation. Numbers only; this record is the owner's and no agent's input."""
    before = measure_quality(original_root, original["inventory"], encoder)
    after = measure_quality(delivered_root, delivered["inventory"], encoder, original_root)

    def bare(measurement, quality):
        parts = quality["composition"]
        return measurement["total_tokens"] - parts["python_comment_tokens"] - parts["python_docstring_tokens"]

    def share(value, base):
        return round(100 * value / base, 2) if base else None

    return {"schema_version": 1, "status": "measured",
            "original": {"total_tokens": original["total_tokens"], **before},
            "delivered": {"total_tokens": delivered["total_tokens"], **after},
            "summary": {"total_retained_percent": share(delivered["total_tokens"], original["total_tokens"]),
                        "undocumented_retained_percent": share(bare(delivered, after), bare(original, before)),
                        "documented_percent": {"original": before["documentation"]["documented_percent"],
                                               "delivered": after["documentation"]["documented_percent"]}}}

