# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The prompt catalog: every reusable instruction text an agent reads, in prompts.json beside this module.

``text(id)`` is one entry's text, ``render(id, **slots)`` fills its ``${slot}`` places,
``policy()`` is the structured rewrite policy and ``reason_codes()`` the declared table of the
codes a producer's work is refused or voided with. The file ships in the wheel, so nothing here
depends on a checkout or on the working directory. Callers read it when they need a text, not
when they are imported (the MCP server, whose instructions are fixed when it starts, is the one
exception): a catalog that cannot be used stops the step that needs a text, with the place of
the fault, and nothing before it. See README.md beside this module for how to edit it.
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from collections.abc import Mapping
from importlib.resources import files
from string import Template

FILE = "prompts.json"
ROLES = ("author", "controller", "examiner", "solver", "judge", "test_designer", "test_reviewer",
         "review_chat", "host")
_ID = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+\Z")
_FIELDS = {"roles", "title", "slots", "text"}
# The table of reason codes: whose work a code refuses or voids, and the words that stand in a row's
# ``told`` where no entry tells the producer its rule (``reason_codes`` says what a row holds and each word means).
PRODUCERS = ("test_designer", "author")
LOCAL_CHECK, RUN_ONLY, UNTOLD, NOBODY = "local check", "run only", "untold", "nobody asked"
TOLD = (LOCAL_CHECK, RUN_ONLY, UNTOLD, NOBODY)
ALONE = (RUN_ONLY, UNTOLD, NOBODY)  # each says that the producer reads nothing before: it stands alone, with why
_CODE = re.compile(r"[a-z][a-z0-9_]*\Z")
# Where a code is enforced: a file of the package, and after a colon the function (or Class.method) in it.
_PLACE = re.compile(r"[a-z][a-z0-9_]*(?:/[a-z][a-z0-9_]*)*\.py(?::[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)?\Z")
_DATA = re.compile(r"[a-z][a-z0-9_]*(?:/[a-z][a-z0-9_]*)*\.json\Z")  # a data file of the package that holds a rule
_ROW = {"code", "producer", "enforced", "ecosystems", "told"}
_ROW_MAY = {"words", "gap", "said", "data", "why"}
_CALL = re.compile(r"\bprompts\s*\.\s*(?:text|render)\b")  # how a source asks for an entry (see _asked)
_CACHE = None  # (what the file was when it was read, its catalog, whether it had just been written)
_REQUIRED = None  # what the file was when ``require`` last found it usable with the package's code
# The catalog ``require`` last found usable, with the file it was read from and what the code asks of it:
# (the file, the catalog, the ids the code names, those it takes as plain text, its render calls). A process
# that asked for a checked catalog reads this copy wherever a later look at that file gives none it can use.
_HELD = None
_REFUSED = None  # what that file was when a later look found it unusable: it is not read again while it stays so
# How a slot's value says that the code fills what a call renders once more, with ``%`` or with format (_unfit).
_PERCENT, _BRACES = re.compile(r"%[#0 +-]*\d*(?:\.\d+)?[sdrfgi]"), re.compile(r"\{\w*\}")
_SETTLED = 2_000_000_000  # nanoseconds after which a file's timestamps tell a rewrite apart


class PromptCatalogError(ValueError):
    """prompts.json cannot be used; the message says where and why."""


def _resource():
    return files(__package__).joinpath(FILE)


def _unique(pairs):
    found = {}
    for key, value in pairs:
        if key in found:
            raise PromptCatalogError(FILE + " has the key " + json.dumps(key) + " twice in one object")
        found[key] = value
    return found


def _written(line):
    """Whether an element of an entry's text is in a form the file may hold: a line, or a line's sentences."""
    if isinstance(line, list):
        return bool(line) and all(isinstance(part, str) and part and part == part.strip() and _written(part)
                                  for part in line)
    return isinstance(line, str) and "\n" not in line and "\r" not in line


def lines(text):
    """An entry's ``text`` as the file holds it, as its lines: an element is a line, or the list of
    a line's sentences, which one space joins. The file holds a long paragraph that way so that a
    change of one sentence is a change of one line of the file; what a reader gets is the same."""
    return [line if isinstance(line, str) else " ".join(line) for line in text]


def parse(raw):
    """The catalog in ``raw`` (the file's text) as the file holds it, checked: every entry is whole
    and declares the slots its text uses. ``lines`` gives the lines of an entry's text."""
    try:
        data = json.loads(raw, object_pairs_hook=_unique)
    except json.JSONDecodeError as exc:
        raise PromptCatalogError(FILE + " is not valid JSON at line " + str(exc.lineno) + ", column "
                                 + str(exc.colno) + ": " + exc.msg) from None
    if (not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1
            or not isinstance(data.get("prompts"), dict) or not isinstance(data.get("policy"), dict)
            or set(data) - {"schema_version", "about", "prompts", "policy", "reason_codes"}):
        raise PromptCatalogError(FILE + " needs schema_version 1, prompts and policy (and may have about and "
                                 "reason_codes)")
    requirements = data["policy"].get("requirements", [])
    if (not isinstance(requirements, list)
            or any(not isinstance(item, dict) or not isinstance(item.get("id"), str)
                   or not isinstance(item.get("requirement"), str) for item in requirements)
            or len({item["id"] for item in requirements}) != len(requirements)):
        raise PromptCatalogError(FILE + " policy needs requirements as a list of {id, requirement} with distinct ids")
    for key, entry in data["prompts"].items():
        where = FILE + " entry " + json.dumps(key)
        if not _ID.fullmatch(key):
            raise PromptCatalogError(where + " needs an id like role.name in lower case")
        if not isinstance(entry, dict) or set(entry) - _FIELDS or not {"roles", "title", "text"} <= set(entry):
            raise PromptCatalogError(where + " needs roles, title and text (and may have slots)")
        roles, written, slots = entry["roles"], entry["text"], entry.get("slots", {})
        if not isinstance(roles, list) or not roles or len(set(map(str, roles))) != len(roles) or set(map(str, roles)) - set(ROLES):
            raise PromptCatalogError(where + " needs roles from: " + ", ".join(ROLES))
        if not isinstance(entry["title"], str) or not entry["title"].strip():
            raise PromptCatalogError(where + " needs a title")
        if not isinstance(written, list) or not written or not all(map(_written, written)):
            raise PromptCatalogError(where + " needs text as a list of lines, each a string without a line break or "
                                     "the list of its sentences (such strings, none empty or with white space at an end)")
        if not isinstance(slots, dict) or any(not isinstance(value, str) or not value.strip() for value in slots.values()):
            raise PromptCatalogError(where + " needs slots as an object of name: what fills it")
        template = Template("\n".join(lines(written)))  # a slot is filled in the line its sentences make
        used = set(template.get_identifiers())
        if used != set(slots) or (slots and not template.is_valid()):
            raise PromptCatalogError(where + " declares the slots " + json.dumps(sorted(slots))
                                     + " and its text uses " + json.dumps(sorted(used)))
    if "reason_codes" in data:
        _table(data["reason_codes"], data["prompts"])
    return data


def _distinct(value, form=None):
    """Whether ``value`` is a list of distinct strings, none empty (each of the form ``form``), and not empty itself."""
    return (isinstance(value, list) and bool(value) and len(set(map(str, value))) == len(value)
            and all(isinstance(item, str) and item and (form is None or form.fullmatch(item)) for item in value))


def _table(table, entries):
    """Refuses a table of reason codes that is not whole: ``about`` and ``rows``, each row with the fields
    ``reason_codes`` describes. Beyond their form: an entry of ``told`` is one the producer reads and has
    its ``words``; one of ALONE stands alone, with ``why`` and without ``gap``; an entry of ``said`` is one
    the producer reads, none of its tellings, and none where no producer reads anything; a code has one
    row for an ecosystem."""
    where = FILE + " reason_codes"
    if (not isinstance(table, dict) or set(table) != {"about", "rows"} or not isinstance(table["about"], str)
            or not table["about"].strip() or not isinstance(table["rows"], list)):
        raise PromptCatalogError(where + " needs about, a sentence on the table, and rows, a list")
    seen = set()

    def sentence(value):
        return isinstance(value, str) and bool(value.strip()) and value == value.strip() and "\n" not in value

    for index, row in enumerate(table["rows"], 1):
        place = where + " row " + str(index) + (" (" + row["code"] + ")" if isinstance(row, dict)
                                                 and isinstance(row.get("code"), str) else "")
        if (not isinstance(row, dict) or not _ROW <= set(row) or set(row) - _ROW - _ROW_MAY
                or not isinstance(row["code"], str) or not _CODE.fullmatch(row["code"])
                or row["producer"] not in PRODUCERS or not _distinct(row["enforced"], _PLACE)
                or not _distinct(row["ecosystems"]) or not _distinct(row["told"])
                or "said" in row and not _distinct(row["said"]) or "data" in row and not _distinct(row["data"], _DATA)
                or any(name in row and not sentence(row[name]) for name in ("why", "gap"))
                or "words" in row and not (isinstance(row["words"], dict) and all(map(sentence, row["words"].values())))):
            raise PromptCatalogError(place + " needs code, producer (" + " or ".join(PRODUCERS) + "), enforced (a list "
                                     "of file.py or file.py:function), ecosystems and told (lists of distinct "
                                     "names), and may have words (entry: words of it), said (a list of entries), "
                                     "data (a list of file.json), gap and why (a sentence each)")
        told = [name for name in row["told"] if name not in TOLD]
        for name in told:
            if row["producer"] not in entries.get(name, {}).get("roles", ()):
                raise PromptCatalogError(place + " is told by " + json.dumps(name) + ", which is no entry its producer "
                                         "reads and none of: " + ", ".join(TOLD))
        if set(row.get("words", {})) != set(told):
            raise PromptCatalogError(place + " needs words for each entry that tells it, and for nothing else: the "
                                     "words of the entry's sentence that state the rule")
        alone = [name for name in row["told"] if name in ALONE]
        if alone and (len(row["told"]) > 1 or "why" not in row or "gap" in row):
            raise PromptCatalogError(place + " is " + json.dumps(alone[0]) + ", which says that its producer reads "
                                     "nothing before: it stands alone, without a gap, and says why")
        for said in row.get("said", ()):
            if (row["producer"] not in entries.get(said, {}).get("roles", ()) or said in row["told"]
                    or row["told"] in ([UNTOLD], [NOBODY])):
                raise PromptCatalogError(place + " says its refusal in " + json.dumps(said) + ", which is no entry its "
                                         "producer reads, or is one of its tellings, or no producer reads anything")
        for ecosystem in row["ecosystems"]:
            if (row["code"], ecosystem) in seen:
                raise PromptCatalogError(place + " is a second row of its code for " + json.dumps(ecosystem))
            seen.add((row["code"], ecosystem))


def catalog():
    """The parsed catalog, the text of each entry as its lines. A file on disk is read again when it
    changes; do not modify the result."""
    global _CACHE, _REFUSED
    resource = _resource()
    fresh = False
    try:
        status = os.stat(resource)
        state = (str(resource), status.st_mtime_ns, status.st_ctime_ns, status.st_size, status.st_ino)
        # A file written within the clock's tick of this look could be written again and look the
        # same: until its timestamps have settled it is read each time.
        fresh = time.time_ns() - max(status.st_mtime_ns, status.st_ctime_ns) < _SETTLED
    except TypeError:
        state = (str(resource),)  # not a file on disk (inside an archive): it does not change, read it once
    except OSError:
        state = None  # the read below says what is wrong
    cached = _CACHE
    if cached is not None and state is not None and cached[0] == state and not cached[2]:
        return cached[1]
    # A process that asked for a checked catalog (require) holds the copy it checked, and goes on with that
    # copy wherever the file gives none it can use: one look at the file failed, the file cannot be read or is
    # not whole (an installation that is being written again), or it no longer fits what this process's code
    # asks of it. Before, any of these stopped a step hours into a job, at a text that needed no file
    # when it was a sentence in the code. A changed file that is whole and fits is taken, as it always was.
    held = _HELD if _HELD is not None and _HELD[0] == str(resource) else None
    if held is not None and (state is None or state == _REFUSED):
        return held[1]
    try:
        try:
            raw = resource.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise PromptCatalogError(FILE + " cannot be read from the installed package: " + type(exc).__name__) from None
        value = parse(raw)
        for entry in value["prompts"].values():
            entry["text"] = lines(entry["text"])
        if held is not None:
            _usable(value["prompts"], *held[2:])
    except PromptCatalogError:
        if held is None:
            raise
        _REFUSED = state
        return held[1]
    _CACHE = (state, value, fresh)
    return value


def _entry(key):
    try:
        return catalog()["prompts"][key]
    except KeyError:
        raise PromptCatalogError(FILE + " has no entry " + json.dumps(key)) from None


def text(key):
    """An entry's text: its lines joined, without a final line break. Callers add their separators."""
    return "\n".join(_entry(key)["text"])


def render(key, /, **values):
    """An entry's text with each ``${slot}`` replaced once by its value; inserted task data is never
    interpreted. The values are exactly the slots the entry declares; an entry without slots is
    its text as it stands."""
    entry = _entry(key)
    slots = set(entry.get("slots", {}))
    if set(values) != slots:
        raise PromptCatalogError(FILE + " entry " + json.dumps(key) + " takes the slots " + json.dumps(sorted(slots))
                                 + ", not " + json.dumps(sorted(values)))
    joined = "\n".join(entry["text"])
    return Template(joined).substitute(values) if slots else joined


class Table(Mapping):
    """A table of phrases that are entries of the catalog, by the keys the code has for them. ``readers`` maps
    each key to a function that reads its entry (``lambda: prompts.text("role.name")``, so that every id is
    named where the catalog's check finds it); ``table[key]`` is that entry's text, read when it is asked and
    never when the module that holds the table is imported. The keys keep the order they are written in, and
    whether a key is one of the table's is asked of the keys alone, without reading anything."""

    def __init__(self, readers):
        self._readers = dict(readers)

    def __getitem__(self, key):
        return self._readers[key]()

    def __contains__(self, key):
        return key in self._readers

    def __iter__(self):
        return iter(self._readers)

    def __len__(self):
        return len(self._readers)


def policy():
    """The structured rewrite policy; the caller's own copy."""
    return copy.deepcopy(catalog()["policy"])


def reason_codes():
    """The rows of the declared table of reason codes, in the file's order; the caller's own copy.

    A row is one code with which the work of a ``producer`` (a test designer's file, an author's
    files) is refused or voided: ``enforced``, the files of the package that put the code on such
    work (``file.py`` or ``file.py:function``); ``ecosystems``, the ecosystems of the work it is said
    of (a name of ecosystems.json, or of a language whose designed files the compiled toolkit builds:
    languages.compiled); ``told``, how the producer learns of the rule before it writes: the ids of the entries that
    say it, each with the words of its sentence in ``words``, and LOCAL_CHECK where the program the
    producer is handed reports the code on its own work; or alone, with ``why``, RUN_ONLY (nothing
    says it before a run does), UNTOLD (it is kept from the producer) or NOBODY (no producer is
    asked). Where a row has them: ``gap``, on which paths the producer is refused without having
    read a telling; ``said``, the entries that hold the words the producer reads when its work is
    refused, which are no telling; ``data``, the data files of the package that hold the rule;
    ``why``, what a telling leaves open. A catalog without the table has no row."""
    return copy.deepcopy(catalog().get("reason_codes", {}).get("rows", []))


def entries():
    """id -> {"roles", "title", "slots", "text"} for every entry, in the file's order; the caller's own copy."""
    return {key: {"roles": list(entry["roles"]), "title": entry["title"], "slots": dict(entry.get("slots", {})),
                  "text": "\n".join(entry["text"])} for key, entry in catalog()["prompts"].items()}


def dumps(data):
    """The catalog's one written form: what scripts/prompt_catalog.py writes and ``problems`` expects.

    JSON indented by two spaces, and each row of the table of reason codes on one line of the
    file, so that the table reads as one and a change of one code is a change of one line."""
    table = data.get("reason_codes") if isinstance(data, dict) else None
    if not isinstance(table, dict) or not isinstance(table.get("rows"), list) or not table["rows"]:
        return json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    parts = []
    for key, value in data.items():
        if key == "reason_codes":
            fields = [json.dumps(name, ensure_ascii=False) + ": " + (
                "[\n" + ",\n".join("      " + json.dumps(row, ensure_ascii=False) for row in item) + "\n    ]"
                if name == "rows" else json.dumps(item, indent=2, ensure_ascii=False).replace("\n", "\n    "))
                for name, item in value.items()]
            written = "{\n" + ",\n".join("    " + field for field in fields) + "\n  }"
        else:
            written = json.dumps(value, indent=2, ensure_ascii=False).replace("\n", "\n  ")
        parts.append("  " + json.dumps(key, ensure_ascii=False) + ": " + written)
    return "{\n" + ",\n".join(parts) + "\n}\n"


def _usable(data, named, plain, calls):
    """Raises PromptCatalogError for the first thing the package's code cannot do with the entries
    ``data``: an id it names that is no entry (``named``), an entry with slots that it takes as plain
    text (``plain``), a call that cannot be made with its entry (``calls``: _unfit)."""
    missing = sorted(named - set(data))
    if missing:
        raise PromptCatalogError(FILE + " has no entry " + json.dumps(missing[0]) + ", which the code asks for"
                                 + (" (and " + str(len(missing) - 1) + " more)" if len(missing) > 1 else ""))
    unfilled = sorted(key for key in plain if data[key].get("slots"))
    if unfilled:
        raise PromptCatalogError(FILE + " entry " + json.dumps(unfilled[0]) + " has slots, and the code takes its "
                                 "text without filling them")
    unfit = _unfit(data, calls)
    if unfit:
        raise PromptCatalogError(unfit[0] + (" (and " + str(len(unfit) - 1) + " more such calls)" if len(unfit) > 1 else ""))


def _unfit(data, calls):
    """What the render calls of the package's code (``calls``: _asked) cannot do with the entries
    ``data``, as sentences: a call that gives other slots than its entry declares, and an entry whose
    own words break the fill the code makes after it. A call that gives a slot a printf conversion
    ("%s") fills the rendered text with ``%`` afterwards, and one that gives a field in braces fills it
    with ``format``: a percent sign in such an entry's own text, or a brace, is read as a place to fill
    (doubled, it is the sign itself and is let pass). A call that gives its slots as ``**values`` is
    not judged: only a run knows the names."""
    found = []
    for key, names, fill, place in calls:
        entry = data.get(key)
        if entry is None:
            continue
        slots = set(entry.get("slots", {}))
        where = FILE + " entry " + json.dumps(key)
        if names is not None and names != slots:
            found.append(where + " takes the slots " + json.dumps(sorted(slots)) + ", and the code (" + place
                         + ") gives it " + json.dumps(sorted(names)))
            continue
        if fill is None:
            continue
        own = Template("\n".join(lines(entry["text"]))).safe_substitute(dict.fromkeys(slots, ""))
        if fill == "%" and "%" in own.replace("%%", ""):
            found.append(where + " holds a percent sign, and the code (" + place + ") fills what it renders with %: "
                         "write %% for the sign")
        if fill == "{}" and ("{" in own.replace("{{", "") or "}" in own.replace("}}", "")):
            found.append(where + " holds a brace, and the code (" + place + ") fills what it renders with format: "
                         "write {{ and }} for the signs")
    return found


def require():
    """Read and check the whole catalog now, for a job at its start; a fault raises PromptCatalogError
    with its place. The file is whole (``parse``), every id the package's code asks for is an entry,
    no entry with slots is taken as plain text, and every render call the code makes can be made
    with its entry: the slots it gives are the ones the entry declares, and an entry that the code
    fills once more with ``%`` or ``format`` holds no sign that breaks that fill (_unfit).

    A text is otherwise read when it is needed, which for a note or a refusal can be hours into a
    job, and several steps take a ValueError where they build a text for a failure of their own (a
    review whose prompt cannot be built is recorded as not made). A job that asks here stops before
    its first step instead. The package's sources are read once per process for a file that has
    not changed since. A source that cannot be read (a folder that cannot be listed, a file that
    is no UTF-8 or does not parse) is a fault too: what it asks of the catalog is not known. An
    installation without sources (compiled files alone) names nothing to compare and starts; a
    fault of its catalog then shows where a text is read, and ends the job as a catalog's fault
    there (execution.WORKER_STOPS).

    The process then holds the catalog it checked (_HELD), and a later read of a text falls back on
    that copy where the file gives none that can be used (``catalog``): a fault of the file after
    the start is no fault of a job that began with a usable one. This look itself takes no copy
    in the file's place: what is wrong with the file now is raised."""
    global _REQUIRED, _HELD
    held, _HELD = _HELD, None
    value = catalog()
    cached = _CACHE
    state = cached[0] if cached is not None and not cached[2] else None
    resource = str(_resource())
    if state is not None and state == _REQUIRED and held is not None and held[0] == resource:
        _HELD = held
        return
    named, _, plain, _, calls, unread = _asked(files(__package__.rsplit(".", 1)[0]))
    if unread:
        # A source this check cannot read may name an entry that is not there: said as the installation's
        # fault it is, where a folder that cannot be listed ended the job as a pipeline that could not complete
        # and a file that does not parse was passed over without a word.
        raise PromptCatalogError(FILE + " could not be checked against the package's code: " + unread[0]
                                 + (" (and " + str(len(unread) - 1) + " more)" if len(unread) > 1 else ""))
    _usable(value["prompts"], named, plain, calls)
    _REQUIRED = state
    _HELD = (resource, value, named, plain, calls)


def problems():
    """What is wrong with the installed catalog and its use, as sentences; empty when nothing is.

    Beyond what ``parse`` refuses: the file is in its written form, the package's code names
    every id it asks for (prompts.text("role.name"), or one of two by a condition), every such id
    exists, every entry is asked for, every render call can be made with its entry (_unfit: also
    for an entry no view renders), the prompts directory holds no other text, every view of what an
    agent reads can be made, and the table of reason codes names what the package has
    (_table_problems)."""
    try:
        raw = _resource().read_text(encoding="utf-8")
        data = parse(raw)
    except (OSError, UnicodeDecodeError) as exc:
        return [FILE + " cannot be read: " + type(exc).__name__]
    except PromptCatalogError as exc:
        return [str(exc)]
    found = []
    if dumps(data) != raw:
        found.append(FILE + " is not in its written form; python scripts/prompt_catalog.py format rewrites it")
    package = files(__package__.rsplit(".", 1)[0])
    named, built, plain, read, calls, unread = _asked(package)
    for place in unread:
        found.append("What the package's code asks of " + FILE + " is not known where it cannot be read: " + place)
    unfilled = {key for key in plain if data["prompts"].get(key, {}).get("slots")}
    known = set(data["prompts"])
    for place in sorted(built):
        found.append("A call builds the id of its entry instead of naming it, so its use cannot be checked: " + place)
    for key in sorted(named - known):
        found.append("The code asks for the entry " + json.dumps(key) + ", which " + FILE + " does not have")
    for key in sorted(unfilled):
        found.append("The code takes the text of " + json.dumps(key) + " without filling its slots (prompts.render fills them)")
    found += _unfit(data["prompts"], calls)
    for key in sorted(known - named) if read else []:  # an installation without its sources names nothing to compare
        found.append(FILE + " entry " + json.dumps(key) + " is named nowhere in the package's code")
    directory = package.joinpath("prompts")
    extra = sorted(item.name for item in directory.iterdir()
                   if item.name not in {"__init__.py", "__pycache__", FILE, "README.md"})
    if extra:
        found.append("The prompts directory holds other files, which nothing loads: " + ", ".join(extra))
    found += _table_problems(data.get("reason_codes", {}).get("rows", []), package if read else None, data["prompts"])
    try:
        from .. import prompt_views
        prompt_views.views()
    except Exception as exc:  # whatever stops a text from being made is what this reports
        found.append("A text an agent reads cannot be made: " + type(exc).__name__ + ": " + str(exc))
    return found


def _table_problems(rows, package, entries):
    """What the rows of the table of reason codes say that the catalog and the package do not hold,
    as sentences: a row out of the order of the codes, words that the entry they are said to be of
    does not hold (``entries``: the catalog's, as the file has them), an ecosystem that neither the
    table of ecosystems has nor the table of languages builds designed files for with a compiled
    toolkit (languages.compiled), a file or a function that is not there, and a code that stands as a
    string in none of the files that are said to enforce it (where a constant holds the code, the
    file of the constant is one of them). ``package``: None for an installation without its sources,
    which has no file to compare."""
    import ast

    found, trees = [], {}
    codes = [row["code"] for row in rows]
    if codes != sorted(codes):
        found.append(FILE + " reason_codes: the rows are not in the order of their codes")
    try:
        from .. import ecosystems, languages
        known = set(ecosystems.names()) | set(languages.compiled())
    except Exception as exc:  # the table of ecosystems cannot be read: said once, not for every row
        known = None
        found.append(FILE + " reason_codes: the ecosystems cannot be compared: " + type(exc).__name__)

    def tree(name):
        if name not in trees:
            try:
                trees[name] = ast.parse(package.joinpath(*name.split("/")).read_text(encoding="utf-8"))
            except (OSError, SyntaxError, UnicodeDecodeError):
                trees[name] = None
        return trees[name]

    def defines(module, name):
        scope = module.body
        for part in name.split("."):
            scope = next((node.body for node in scope if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                          and node.name == part), None)
            if scope is None:
                return False
        return True

    for row in rows:
        where = FILE + " reason_codes row " + json.dumps(row["code"])
        for name, words in row.get("words", {}).items():
            # The sentence that tells the rule is gone, or reads otherwise: the row no longer says where it is told.
            if words not in "\n".join(lines(entries[name]["text"])):
                found.append(where + " is told by " + json.dumps(name) + ", which does not hold the words " + json.dumps(words))
        for name in sorted(set(row["ecosystems"]) - known) if known is not None else ():
            found.append(where + " names the ecosystem " + json.dumps(name) + ", which ecosystems.json does not have "
                         "and which is no language of languages.json with a compiled toolkit")
        for name in row.get("data", ()) if package is not None else ():
            if not package.joinpath(*name.split("/")).is_file():
                found.append(where + " names the data file " + json.dumps(name) + ", which the package does not have")
        written = package is None
        for place in row["enforced"] if package is not None else ():
            name, _, function = place.partition(":")
            module = tree(name)
            if module is None:
                found.append(where + " is enforced in " + json.dumps(name) + ", which is no file of the package that can be read")
                continue
            if function and not defines(module, function):
                found.append(where + " is enforced in " + json.dumps(place) + ", and the file defines no such function")
            written = written or any(isinstance(node, ast.Constant) and node.value == row["code"] for node in ast.walk(module))
        if not written:
            found.append(where + " stands as a string in none of the files that are said to enforce it")
    return found


def _asked(package):
    """What the package's code asks of the catalog: the ids it names (prompts.text("role.name") or
    prompts.render, or one of two by a condition), the places that build an id instead, the ids it
    takes as plain text, how many of its sources could be read, its render calls: for each id
    of one, (the id, the slots the call gives or None where it gives them as ``**values``, how the
    code fills the rendered text once more ("%", "{}" or None: a slot given a printf conversion or
    a field in braces as a plain string), the file and line); and what could not be read, each as
    "the folder or file, by its place in the package (the kind of error)"."""
    import ast

    named, built, plain, read, calls, unread = set(), [], set(), 0, [], []
    for path, place in _sources(package, unread):
        try:
            source = path.read_text(encoding="utf-8")
            # Only a source that holds such a call is parsed: the others, most of the package and most
            # of the time this takes, are read and no more.
            tree = ast.parse(source) if _CALL.search(source) else None
        except (OSError, SyntaxError, UnicodeDecodeError) as exc:
            unread.append("the file " + place + " (" + type(exc).__name__ + ")")
            continue
        read += 1
        if tree is None:
            continue
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"text", "render"} and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "prompts"):
                ids = _named(node.args[0])
                if ids is None:
                    built.append(path.name + " line " + str(node.lineno))
                named.update(ids or [])
                if node.func.attr == "text":
                    plain.update(ids or [])
                    continue
                given = [keyword.value.value for keyword in node.keywords
                         if isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str)]
                fill = ("%" if any(_PERCENT.fullmatch(value) for value in given)
                        else "{}" if any(_BRACES.fullmatch(value) for value in given) else None)
                names = None if any(keyword.arg is None for keyword in node.keywords) else {
                    keyword.arg for keyword in node.keywords}
                calls += [(key, names, fill, path.name + " line " + str(node.lineno)) for key in ids or []]
    return named, built, plain, read, calls, unread


def _named(node):
    """The ids an argument names: a string, or one of two by a condition; None when it is built."""
    import ast

    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.IfExp):
        chosen = [_named(node.body), _named(node.orelse)]
        return None if None in chosen else chosen[0] + chosen[1]
    return None


def _sources(package, unread):
    """The package's Python files, each with its place in the package (it is installed as files; an
    archive has none to read here). A folder that cannot be listed is added to ``unread`` and passed
    over: its files are not known."""
    pending = [(package, "")]
    while pending:
        folder, above = pending.pop()
        try:
            items = list(folder.iterdir())
        except OSError as exc:
            unread.append("the folder " + (above.rstrip("/") or ".") + " (" + type(exc).__name__ + ")")
            continue
        for item in items:
            if item.is_dir():
                if item.name != "__pycache__":
                    pending.append((item, above + item.name + "/"))
            elif item.name.endswith(".py"):
                yield item, above + item.name
