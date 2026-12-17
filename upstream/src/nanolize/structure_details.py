# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a review page on its owner's machine is told beyond the manifest's structure block.

The block of a bound manifest holds, for every ordered pair of capabilities, how many references
the index resolved, by kind. Where those references are (file, line, symbol), the pairs the index
only guessed at (hints) and the names of the files it has no entry for are in the binding report,
a private file beside the index (the report of understanding.bind_understanding, written there
by cli_workflow.bind_understanding_artifacts). None of that is in a manifest, a plan or the
public view of one, and so none of it reaches a page that can be shared.

``local_details`` reads the report for a plan and reduces it, by name, to what a page shows: the
places of each fact relation, the hint pairs with their places, the unindexed files. The review
service answers its own page with it on a route that the public gateway does not forward
(execution_server.ReviewHandler._structure). Symbol names stay names here: nothing is looked up in
the index, and there is no view of one symbol.

``scope_findings`` does the same for the scope check a review made when it started
(scope_check.check_scope; the review keeps the report in its own directory): a page that may be
shared has the classes and their counts (public_view), the review's own page on its owner's
machine also the findings themselves, each with its files, lines and names, and with the marks
the check puts on a finding (guarded, the form of an import, what a declared dependency would do
to a pair).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat

from .records import loads_strict

MAX_REPORT_BYTES = 64 * 1024 * 1024   # a binding report that is larger is not read
MAX_ANSWER_BYTES = 4 * 1024 * 1024    # what one page is sent; the places of a pair are cut to fit
SITES_PER_PAIR = 50                   # the examples of one relation that a page lists
MAX_REPORTS = 256                     # report files looked at for the one that belongs to the plan
MAX_NAME = 500
_KINDS = ("imports", "calls", "instantiates", "references", "extends", "decorates")
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_REPORT = re.compile(r"binding-[a-f0-9]{16}\.json\Z")
_RESOLVER = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,49}\Z")  # how the index matched a hint, as the bind passes it on
_SEPARATOR = " -> "


def _unavailable(reason):
    return {"schema_version": 1, "available": False, "reason": reason}


def _candidates(store):
    """The report files of a store, the plan's expected name aside: ``<store>/<tree>/binding-<16
    hex>.json``, sorted by path. Nothing behind a link: neither the store nor a tree directory may
    be one (the bind refuses both when it writes), and a file that is one is not read (_read)."""
    store = Path(store)
    try:
        if store.is_symlink():
            return []
        return sorted(path for path in store.glob("*/binding-*.json")
                      if _REPORT.fullmatch(path.name) and not path.parent.is_symlink())
    except OSError:
        return []


def listing(store):
    """What a store's report files are, without reading one: each path with its size and time. A
    service keeps an answer that found no report for as long as this stays the same."""
    result = []
    for path in _candidates(store) if store is not None else []:
        try:
            info = os.lstat(path)
        except OSError:
            continue
        result.append((str(path), info.st_size, info.st_mtime_ns))
    return tuple(result)


def _read(path):
    """A report file's JSON object, or None: a regular file of bounded size, not a link to one."""
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return None
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_REPORT_BYTES:
            return None
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            raw = handle.read(MAX_REPORT_BYTES + 1)
    except OSError:
        return None
    finally:
        os.close(descriptor)
    if len(raw) > MAX_REPORT_BYTES:
        return None
    try:
        value = loads_strict(raw.decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _report(plan, block, store):
    """The binding report of the bind that wrote ``block``: the file named after the plan's
    manifest first, then the others, and of them the one whose two digests are the block's. A
    report of another bind (another manifest, another index) describes other relations."""
    found = _candidates(store)
    expected = "binding-" + str(plan.get("manifest_sha256", ""))[:16] + ".json"
    found.sort(key=lambda path: path.name != expected)  # stable: the expected name first, the rest by path
    for path in found[:MAX_REPORTS]:
        report = _read(path)
        if (report is not None and report.get("graph_sha256") == block["graph_sha256"]
                and report.get("ownership_sha256") == block["ownership_sha256"]):
            return report
    return None


def _pair(key, known):
    """The two capabilities of a report's key "A -> B", or None for anything else."""
    if not isinstance(key, str) or key.count(_SEPARATOR) != 1:
        return None
    source, target = key.split(_SEPARATOR)
    return (source, target) if source in known and target in known and source != target else None


def _site(raw, files, hint=False):
    """One place of a reference as a page lists it, or None when it is not one: the referring file
    and line, the kind, the file referred to and, where the index names it, the symbol. Both files
    are files of the plan, so a page is given no path it does not already have."""
    if (not isinstance(raw, dict) or not isinstance(raw.get("path"), str) or not isinstance(raw.get("to"), str)
            or raw["path"] not in files or raw["to"] not in files
            or not isinstance(raw.get("kind"), str) or raw["kind"] not in _KINDS):
        return None
    line = raw.get("line")
    if line is not None and (type(line) is not int or not 1 <= line <= 10 ** 9):
        return None
    site = {"path": raw["path"], "line": line, "kind": raw["kind"], "to": raw["to"]}
    name = _printable(raw.get("name"), MAX_NAME)
    if name is not None:
        site["name"] = name
    if raw.get("module") is True:
        site["module"] = True
    if hint:
        # How the index matched it: its own word, "missing" where the index says none (an edge without
        # that field is a hint too), "other" for anything that is no plain word.
        resolver = raw.get("resolved_by")
        site["resolved_by"] = ("missing" if resolver is None else
                               resolver if isinstance(resolver, str) and _RESOLVER.fullmatch(resolver) else "other")
    return site


def _sites(raw, files, hint=False):
    return [site for site in (_site(item, files, hint) for item in (raw if isinstance(raw, list) else [])) if site]


def _counts(raw):
    return {kind: raw[kind] for kind in _KINDS
            if isinstance(raw, dict) and type(raw.get(kind)) is int and 0 < raw[kind] <= 10 ** 9}


def local_details(plan, store):
    """The examples, hint pairs and unindexed files of ``plan``'s bind, for its owner's page.

    ``plan`` is the plan a review holds, with its block as the manifest has it; ``store`` is the
    directory of the structure indexes (``<state_root>/code-index``). The answer is
    ``{"schema_version": 1, "available": True, "sites": {"A -> B": {"total", "sites"}},
    "hints": {"A -> B": {"counts", "total", "sites"}}, "not_indexed": [...], "sites_per_pair": n,
    "left_out": n}``,
    or ``{"available": False, "reason": code}`` when the plan has no block of this version
    (``no_block``), there is no store (``no_store``), no report in it belongs to the block
    (``no_report``) or the pairs alone exceed the size limit (``too_large``): a page then offers
    no example, and nothing else changes for it.

    Everything is copied by name and checked: a pair is two capabilities of the plan, a file is a
    file of the plan, a kind one of the six, and an entry that is none of that is left out. Of a
    pair's places the first ``sites_per_pair`` are listed; the number is lowered until the whole
    answer is at most MAX_ANSWER_BYTES. ``total`` is how many references the pair has: for a
    relation of the block the sum of its counts, for a hint pair the sum of the report's counts
    (never fewer than the places listed). The report itself stops listing places after a limit of
    its own and says how many it left out (``sites_left_out``, passed on as ``left_out``); a
    relation of the block whose places it lists none of has an entry all the same, with its total
    and no place.
    """
    block = plan.get("understanding") if isinstance(plan, dict) else None
    if (not isinstance(block, dict) or type(block.get("schema_version")) is not int or block["schema_version"] != 2
            or not all(isinstance(block.get(key), str) and _HASH.fullmatch(block[key])
                       for key in ("graph_sha256", "ownership_sha256"))):
        return _unavailable("no_block")
    if store is None or not Path(store).is_dir():
        return _unavailable("no_store")
    report = _report(plan, block, store)
    if report is None:
        return _unavailable("no_report")
    known = {node["id"] for node in plan.get("capabilities", []) if isinstance(node, dict) and isinstance(node.get("id"), str)}
    files = set(plan.get("inventory", {}))
    # How many references each relation of the block has: the total of a pair, whatever the report lists of it.
    references = {}
    for relation in block.get("relations") if isinstance(block.get("relations"), list) else []:
        if isinstance(relation, dict) and isinstance(relation.get("source"), str) and isinstance(relation.get("target"), str):
            key = relation["source"] + _SEPARATOR + relation["target"]
            if _pair(key, known):
                references[key] = sum(_counts(relation.get("counts")).values())
    facts, hints = {key: [] for key, total in references.items() if total}, {}
    for key, raw in (report.get("sites") if isinstance(report.get("sites"), dict) else {}).items():
        places = _sites(raw, files)
        if _pair(key, known) and places:
            facts[key] = places
    for key, raw in (report.get("hints") if isinstance(report.get("hints"), dict) else {}).items():
        if not _pair(key, known) or not isinstance(raw, dict):
            continue
        counts, places = _counts(raw.get("counts")), _sites(raw.get("sites"), files, hint=True)
        if counts or places:
            hints[key] = (counts, places)
    listed = report.get("not_indexed") if isinstance(report.get("not_indexed"), list) else []
    not_indexed = sorted({name for name in listed if isinstance(name, str) and name in files})
    left_out = report.get("sites_left_out")
    left_out = left_out if type(left_out) is int and 0 < left_out <= 10 ** 12 else 0

    def answer(limit):
        return {"schema_version": 1, "available": True, "sites_per_pair": limit, "left_out": left_out,
                "sites": {key: {"total": max(len(places), references.get(key, 0)), "sites": places[:limit]}
                          for key, places in sorted(facts.items())},
                "hints": {key: {"counts": counts, "total": max(len(places), sum(counts.values())), "sites": places[:limit]}
                          for key, (counts, places) in sorted(hints.items())},
                "not_indexed": not_indexed}
    limit = SITES_PER_PAIR
    while True:
        result = answer(limit)
        if len(json.dumps(result, allow_nan=False).encode()) <= MAX_ANSWER_BYTES:
            return result
        if limit == 0:
            return _unavailable("too_large")
        limit //= 2


# --- the scope check's findings ---------------------------------------------------------------------------------

SCOPE_ENTRIES = 40   # findings of one class that a page lists; the answer says how many there are
SCOPE_PLACES = 20    # places of one finding (a report lists at most as many)
MAX_SCOPE_BYTES = 2 * 1024 * 1024  # the findings one page is sent; places, then findings, are cut to fit
_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
# The marks of a finding that are a word of a list (scope_check: how the import of a site is guarded, and
# scope_check.FORMS, how a statement brings a left-out module in). A word that is none of these is no mark.
_GUARDS = ("type_checking", "import_error")
_FORMS = ("whole", "star", "names")


def _printable(value, limit=300):
    """``value`` as a name a page shows as text, or None: bounded, and without a character that
    could make a line read as something else. The rule is the one a job tells an author a name
    by (understanding.printable)."""
    from .understanding import printable
    return printable(value, limit)


def _relative(value):
    """``value`` as a path of the repository a page may show, or None: relative, bounded, plain."""
    from .public_view import _relative_path
    return value if isinstance(value, str) and len(value) <= 1000 and _relative_path(value) and _printable(value, 1000) else None


def _line(value):
    return value if type(value) is int and 1 <= value <= 10 ** 9 else None


def _number(value):
    return value if type(value) is int and 0 <= value <= 10 ** 9 else 0


def _ids(value, known):
    return [name for name in value if isinstance(name, str) and name in known] if isinstance(value, list) else []


def _place(**fields):
    """One place of a finding, with the fields that say something: a file, a line, a kind, a name,
    a note (an enum-like word), the capabilities it names. None when it says neither where nor
    what: a kind or a note alone is no place."""
    place = {key: value for key, value in fields.items() if value not in (None, [], "")}
    return place if any(key in place for key in ("file", "line", "name")) else None


def _word(value, default=None):
    """An enum-like word of the report (a kind, how an edge was resolved, a status), or ``default``."""
    return value if isinstance(value, str) and (_CODE.fullmatch(value) or _RESOLVER.fullmatch(value)) else default


def _between_files(item, known, sites, **more):
    """A finding between two files, as a page lists it: the two files with the capabilities that
    own them, how many places it has and the first of them; None when it names no two files."""
    source, target = _relative(item.get("source")), _relative(item.get("target"))
    if source is None or target is None:
        return None
    return {"source": source, "target": target, "source_capabilities": _ids(item.get("source_capabilities"), known),
            "target_capabilities": _ids(item.get("target_capabilities"), known),
            "places": [place for place in sites if place][:SCOPE_PLACES], **more}


def _one_of(value, words):
    """``value`` when it is one of ``words``, else None: a mark is a word of a list or it is not passed on."""
    return value if isinstance(value, str) and value in words else None


def _flags(item, *names):
    """The marks of ``item`` that are set: each of ``names`` that the report says ``true`` of."""
    return {name: True for name in names if item.get(name) is True}


def _site_place(site, hint=False):
    """A site of a finding between two files as a place, or None when it names neither a line nor
    what is referred to. ``guarded`` says how the import of a use is guarded, where the check
    marked the site (one of _GUARDS): the kept code is written to stand without what it imports."""
    if not isinstance(site, dict):
        return None
    # What is referred to: the symbol where the index names it, the statement's own words otherwise.
    return _place(line=_line(site.get("line")), kind=_word(site.get("kind")),
                  name=_printable(site.get("to")) or _printable(site.get("name")),
                  note=("missing" if site.get("by") is None else _word(site.get("by"), "other")) if hint else None,
                  guarded=None if hint else _one_of(site.get("guarded"), _GUARDS))


def _scope_entries(name, value, known):
    """The findings of the class ``name`` as a page lists them (see scope_findings)."""
    listed = value if isinstance(value, list) else []
    entries = []
    for item in listed:
        if not isinstance(item, dict):
            continue
        sites = item.get("sites") if isinstance(item.get("sites"), list) else []
        if name in ("kept_uses_removed", "hints"):
            # A use whose every site is guarded holds no submission back (scope_check._counts): marked.
            entry = _between_files(item, known, [_site_place(site, name == "hints") for site in sites],
                                   total=_number(item.get("site_count")),
                                   **(_flags(item, "also_fact") if name == "hints" else _flags(item, "guarded")))
        elif name == "init_imports_removed_module":
            lines = item.get("lines") if isinstance(item.get("lines"), list) else []
            entry = _between_files(item, known, [_place(line=_line(line), kind="imports", note="whole_module") for line in lines],
                                   total=len(lines))
        elif name == "init_reexports_removed":
            lines = item.get("lines") if isinstance(item.get("lines"), list) else []
            names = [text for text in map(_printable, item.get("names") if isinstance(item.get("names"), list) else []) if text]
            entry = _between_files(item, known, [_place(line=_line(line), kind="imports") for line in lines],
                                   total=_number(item.get("name_count")), names=names[:SCOPE_PLACES],
                                   **({"star": True} if item.get("star") is True else {}))
        elif name == "runs_at_import":
            calls = [_place(file=_relative(module.get("file")), line=_line(call.get("line")), name=_printable(call.get("name")),
                            note="registration" if call.get("registration") is True else None)
                     for module in (item.get("modules") if isinstance(item.get("modules"), list) else []) if isinstance(module, dict)
                     for call in (module.get("calls") if isinstance(module.get("calls"), list) else []) if isinstance(call, dict)]
            # A call is a line or a name in a module's file; the file alone says nothing of a call.
            # How the kept file's statement brings the module in: whole, by a star, or by names.
            form = _one_of(item.get("form"), _FORMS)
            entry = _between_files(item, known, [call for call in calls if call and ("line" in call or "name" in call)],
                                   total=_number(item.get("calls")), registrations=_number(item.get("registrations")),
                                   **({"form": form} if form else {}))
        elif name == "undeclared_dependencies":
            ends = _ids([item.get("from")], known), _ids([item.get("to")], known)
            # What a depends_on for the pair would do: nothing but a re-export in an __init__.py, listed both ways.
            entry = None if not (ends[0] and ends[1]) else {
                "source_capabilities": ends[0], "target_capabilities": ends[1], "total": _number(item.get("site_count")),
                **_flags(item, "init_only", "mutual"),
                "places": [place for place in (
                    _place(file=_relative(site.get("source")), to=_relative(site.get("target")), line=_line(site.get("line")),
                           kind=_word(site.get("kind")), name=_printable(site.get("name")))
                    for site in sites if isinstance(site, dict)) if place][:SCOPE_PLACES]}
        elif name == "interface_gaps":
            owner = _ids([item.get("capability")], known)
            symbols = item.get("symbols") if isinstance(item.get("symbols"), list) else []
            entry = None if not owner else {
                "source_capabilities": owner, "total": _number(item.get("symbol_count")),
                "places": [place for place in (
                    _place(file=_relative(symbol.get("file")), name=_printable(symbol.get("symbol")), note=_word(symbol.get("kind")),
                           capabilities=_ids(symbol.get("used_by"), known), uses=_number(symbol.get("uses")) or None)
                    for symbol in symbols if isinstance(symbol, dict)) if place and place.get("name")][:SCOPE_PLACES]}
        else:
            entry = None
        if entry:
            entries.append(entry)
    if name == "kept_uses_removed":
        # The uses that can hold a submission back first, the guarded ones after them (as an answer's
        # receipt lists them), so that a list that is cut loses a guarded one first; and how many are guarded.
        entries.sort(key=lambda entry: entry.get("guarded") is True)
        return {"count": len(entries), "guarded": sum(1 for entry in entries if entry.get("guarded") is True),
                "entries": entries[:SCOPE_ENTRIES]}
    return {"count": len(entries), "entries": entries[:SCOPE_ENTRIES]}


def scope_findings(record_path, plan):
    """The findings of a review's scope check for its owner's page, or None when the review made
    none (``record_path``: the review's own record, {"mode", "report"}, written when it started).

    ``{"mode", "index", "classes": {name: {"count", "entries"}}, "readiness": {...},
    "bind_missing": {...}}``. An entry is a finding reduced by name to what a page lists: the
    files or capabilities it is between, how many places it has (``total``) and the first of
    them, each a file, a line, a kind, a name and a note where the report has them. A mark of
    the check is passed on where it is what the check writes, and as nothing else: ``guarded``
    (true) on a use whose every site is guarded, with how each site's import is guarded (one of
    _GUARDS) and, beside the class's ``count``, how many of its findings are guarded (those are
    listed after the ones that can hold a submission back); ``form`` (one of _FORMS) on an entry
    of runs_at_import; ``init_only`` and ``mutual`` (true) on an undeclared dependency. Of the
    configuration files no route brings into a candidate, the ones that kept code or kept tests
    name are listed, each with who names it; the others are counted. A capability is one of the
    plan, a path is a relative path, a name is bounded text; an entry that is none of that is
    left out. Of each class the first SCOPE_ENTRIES findings are listed and ``count`` says how
    many there are; where that is still more than MAX_SCOPE_BYTES, the places of each finding and
    then the findings are cut until it fits (the counts stay). Nothing of the report's remedies,
    digests or selection is passed on."""
    record = _read(record_path) if record_path is not None else None
    report = record.get("report") if isinstance(record, dict) else None
    if not isinstance(report, dict) or report.get("operation") != "scope_check" or not isinstance(report.get("counts"), dict):
        return None
    known = {node["id"] for node in plan.get("capabilities", []) if isinstance(node, dict) and isinstance(node.get("id"), str)}
    classes = {name: _scope_entries(name, report.get(name), known)
               for name in ("kept_uses_removed", "init_imports_removed_module", "init_reexports_removed", "runs_at_import",
                            "undeclared_dependencies", "interface_gaps", "hints")}
    resources = report.get("unreachable_resources")
    files = resources.get("files") if isinstance(resources, dict) and isinstance(resources.get("files"), list) else []
    named = []
    for item in files:
        path = _relative(item.get("path")) if isinstance(item, dict) else None
        users = item.get("named_by") if isinstance(item, dict) and isinstance(item.get("named_by"), list) else []
        places = [place for place in (_place(file=_relative(user.get("file")), note=_word(user.get("as")))
                                      for user in users if isinstance(user, dict)) if place]
        if path and places:
            named.append({"source": path, "total": max(_number(item.get("named_by_count")), len(places)),
                          "places": places[:SCOPE_PLACES]})
    classes["unreachable_resources"] = {"count": len(named), "entries": named[:SCOPE_ENTRIES], "files": len(files)}
    readiness = report.get("readiness") if isinstance(report.get("readiness"), dict) else {}
    audits = {}
    for job in ("main", "draft"):
        audit = readiness.get(job)
        if not isinstance(audit, dict):
            continue
        issues = audit.get("issues") if isinstance(audit.get("issues"), list) else []
        # An issue is its code (a word), with the check and the capabilities it names; ``total`` says how many
        # the audit found, of which the first SCOPE_ENTRIES are listed.
        listed = [issue for issue in (
            {key: value for key, value in (("note", _word(item.get("code"))), ("name", _printable(item.get("check"))),
                                           ("capabilities", _ids(item.get("capabilities"), known))) if value}
            for item in issues if isinstance(item, dict)) if issue.get("note")]
        audits[job] = {"status": _word(audit.get("status"), "unknown"),
                       "refuses_submission": audit.get("refuses_submission") is True,
                       "total": len(listed), "issues": listed[:SCOPE_ENTRIES]}
    bound = report.get("bind_missing") if isinstance(report.get("bind_missing"), dict) else {}
    mode = record.get("mode")
    result = {"mode": mode if mode in ("report", "block") else None, "index": _word(report.get("index"), "none"),
              "classes": classes, "readiness": {"status": _word(readiness.get("status"), "not_run"), **audits},
              "bind_missing": {"holds": bound.get("holds") is True, "state": _word(bound.get("state"), "unknown")}}
    for places, entries in ((SCOPE_PLACES, SCOPE_ENTRIES), (8, SCOPE_ENTRIES), (2, SCOPE_ENTRIES), (0, SCOPE_ENTRIES), (0, 8), (0, 0)):
        for held in classes.values():
            held["entries"] = [{**entry, "places": entry["places"][:places],
                                **({"names": entry["names"][:places]} if "names" in entry else {})}
                               for entry in held["entries"][:entries]]
        for audit in audits.values():
            audit["issues"] = audit["issues"][:entries]
        if len(json.dumps(result, allow_nan=False).encode()) <= MAX_SCOPE_BYTES:
            break
    return result
