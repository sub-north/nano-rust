# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rebuild a generated capability view with explicitly publishable data only."""

from __future__ import annotations

import json
import math
import os
import re
import stat
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath

from .capabilities import MAX_FEATURES, _features
from .knowledge import _LOCAL
from .repair_policy import BY_EXIT_STATUS, STOP_REASONS
from .viewer import _execution_config, render_page
from .records import loads_strict
from .recovered_tests import is_recovered_check

MAX_HTML_BYTES = 16 * 1024 * 1024
MAX_CAPABILITIES = 500
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}\Z")
_HASH = re.compile(r"[a-fA-F0-9]{64}\Z")
_ROLES = {"original", "adapted", "contract"}
_STATUSES = {"passed", "regressed", "unverified", "out_of_scope", "not_run", "failed",
             "fixed_baseline_failure", "preexisting_failure"}
_PUBLIC_NOTES = [
    "This public preview contains capability labels, relative file mappings, and summary results.",
    "Source contents, local paths, check commands, and captured output are omitted.",
    "Selection changes stay in this browser. Export decisions to apply them with nanolize.",
    "Passing mapped checks is evidence, not proof of full semantic equivalence.",
]


class _ViewData(HTMLParser):
    """Extract one inert data script, never copy or execute the surrounding HTML."""

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.parts = []
        self.active = False
        self.found = 0
        self.closed = False
        self.markers = set()

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if attributes.get("id") in {"capability-tree", "automatic-sizing"}:
            self.markers.add(attributes["id"])
        if attributes.get("id") == "nanolize-data":
            self.found += 1
            if self.found != 1 or tag != "script" or attributes.get("type") != "application/json":
                raise ValueError("Expected one generated nanolize JSON data script")
            self.active = True

    def handle_startendtag(self, tag, attrs):
        if any(key == "id" and value == "nanolize-data" for key, value in attrs):
            raise ValueError("Invalid nanolize data script")

    def handle_endtag(self, tag):
        if tag == "script" and self.active:
            self.active = False
            self.closed = True

    def handle_data(self, data):
        if self.active:
            self.parts.append(data)


def _read_payload(path: str | Path) -> dict:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Public preview input must be a regular generated HTML file")
        if info.st_size > MAX_HTML_BYTES:
            raise ValueError("nanolize view exceeds the public preview size limit")
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            raw = handle.read(MAX_HTML_BYTES + 1)
    finally:
        os.close(descriptor)
    if len(raw) > MAX_HTML_BYTES:
        raise ValueError("nanolize view exceeds the public preview size limit")
    parser = _ViewData()
    try:
        parser.feed(raw.decode("utf-8"))
        parser.close()
        if (
            parser.found != 1
            or not parser.closed
            or parser.markers != {"capability-tree", "automatic-sizing"}
        ):
            raise ValueError("Input is not a generated nanolize capability view")
        payload = loads_strict("".join(parser.parts))
    except (UnicodeError, RecursionError, json.JSONDecodeError) as error:
        raise ValueError("Invalid generated nanolize capability view") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("plan"), dict):
        raise ValueError("nanolize view has no capability plan")
    return payload


def _number(value, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Invalid numeric metadata in nanolize view")
    if (
        value < 0
        or value > 2**53 - 1
        or not math.isfinite(value)
        or (integer and not isinstance(value, int))
    ):
        raise ValueError("Invalid numeric metadata in nanolize view")
    return value


def _text(value):
    if not isinstance(value, str):
        raise ValueError("Invalid public label in nanolize view")
    return _LOCAL.sub("<path>", value)


def _relative_path(value, *, allow_root=False):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        return False
    if value == ".":
        return allow_root
    if value.startswith(("/", "~")) or any(ord(char) < 32 or ord(char) == 127 for char in value):
        return False
    if any(part in {"", ".", ".."} for part in value.split("/")):
        return False
    return not PurePosixPath(value).is_absolute()


_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")  # enum-like codes only, never text


def _id_list(value, known):
    if not isinstance(value, list) or any(
        not isinstance(item, str) or item not in known for item in value
    ):
        raise ValueError("Invalid capability references in nanolize view")
    return list(dict.fromkeys(value))


def _public_checks(checks, known):
    if not isinstance(checks, list):
        raise ValueError("Invalid check groups in nanolize view")
    result = []
    for check in checks:
        if (
            not isinstance(check, dict)
            or not isinstance(check.get("name"), str)
            or not isinstance(check.get("role", "original"), str)
            or check.get("role", "original") not in _ROLES
        ):
            raise ValueError("Invalid check group metadata in nanolize view")
        if check.get("count") is True:
            # A count check (capabilities.count_checks) is no behavior check: a page shows what it
            # found with the performance, never among the checks of a capability.
            continue
        result.append(
            {
                "name": check["name"],  # an identifier the report matches on, published as given
                "capabilities": _id_list(check.get("capabilities", []), known),
                "role": check.get("role", "original"),
                # A check the test design kept as pinned covers nothing (capabilities.pinned_checks): the
                # planner in the browser and the report's attribution have to know it as the plan does.
                **({"pinned": True} if check.get("pinned") is True else {}),
                # A check of tests a conversion recovered is retired, not mixed, where a selection leaves
                # out a capability it declares (capabilities.classify_checks): the planner has to know which.
                **({"recovered": True} if check.get("recovered") is True or is_recovered_check(check) else {}),
            }
        )
    return result


def _scope(checks, kept):
    """The published checks by their place in a selection, as the plan classifies them
    (capabilities.classify_checks)."""
    result = {"retained": [], "retired": [], "needs_adaptation": []}
    for check in checks:
        ids = set(check["capabilities"])
        group = (
            "retained" if ids <= kept else
            "retired" if ids.isdisjoint(kept) or check.get("recovered") is True else "needs_adaptation"
        )
        result[group].append(check)
    return result


# What a page is given of a manifest's structure block (understanding.py writes the block, schema_version 2).
# Everything here is copied by name; a key that is not named below never reaches a page.
_EDGE_KINDS = ("imports", "calls", "instantiates", "references", "extends", "decorates")
_TOOL_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+_-]{0,49}\Z")
# A block of schema_version 1, or of the provider "graphify", was written by an earlier version of
# nanolize from another tool's graph (the two conditions of understanding.earlier_block, which refuses
# such a block where a manifest is read). Nothing of it is published: a page says that it is there
# and was not read.
_EARLIER_BLOCK = {"schema_version": 1, "earlier_version": True}


def _public_understanding(raw, known):
    """The structure block as a page may hold it: a whitelist by name.

    Of a block of schema_version 2: the provider, the tool's version, the review status, for each
    node its capability, its kind and its three counts (files, indexed files, symbols), for each
    relation its four keys with its counts by kind and the two counts ``from_init`` and
    ``modules``, the four coverage counts and the number of diagnostics. Not published: the
    digests, the source binding with its file list, the tool's extraction version, the text of a
    diagnostic, and whatever else a block holds (the examples, the hint pairs and the names of
    unindexed files are in the private binding report and never in the block).

    The block is held to the shape a bind writes: one relation for an ordered pair of two
    different capabilities, of the kind "related" and the evidence "extracted", with at least one
    count. Anything else is refused, and the page is not made.

    A block of an earlier version is not an error here. Where a manifest is planned, a review
    started or a report made, such a block is refused before any page exists; what still arrives
    is a view an earlier version saved, previewed again (render_public_preview), and whatever a
    caller hands over unchecked. It is reduced to _EARLIER_BLOCK, which a page shows as "written by
    an earlier version". What this returns passes again unchanged, so a page that is already
    public can be previewed.
    """
    if not isinstance(raw, dict):
        raise ValueError("Invalid understanding metadata in nanolize view")
    version = raw.get("schema_version")
    if not isinstance(version, bool) and (version == 1 or raw.get("provider") == "graphify"):
        return dict(_EARLIER_BLOCK)
    if type(version) is not int or version != 2 or raw.get("provider") != "codegraph":
        raise ValueError("Invalid understanding metadata in nanolize view")
    if raw.get("review_status") != "owner_reviewed":  # what is bound is the reviewed manifest: the one status there is
        raise ValueError("Invalid understanding review status")
    tool = raw.get("tool")
    version = tool.get("version") if isinstance(tool, dict) else None
    if not isinstance(version, str) or not _TOOL_VERSION.fullmatch(version):
        raise ValueError("Invalid structure index tool version")
    result = {"schema_version": 2, "provider": "codegraph", "review_status": "owner_reviewed",
              "behavior_verified": False, "tool": {"version": version}, "nodes": [], "relations": []}
    nodes = raw.get("nodes", [])
    relations = raw.get("relations", [])
    if not isinstance(nodes, list) or len(nodes) > MAX_CAPABILITIES:
        raise ValueError("Invalid understanding graph nodes")
    if not isinstance(relations, list) or len(relations) > 50000:
        raise ValueError("Invalid understanding graph relations")
    seen = set()
    for item in nodes:
        if (not isinstance(item, dict) or not isinstance(item.get("capability_id"), str)
                or item["capability_id"] not in known or item["capability_id"] in seen
                or not isinstance(item.get("kind"), str) or item["kind"] != "capability"):
            raise ValueError("Invalid understanding capability mapping")
        seen.add(item["capability_id"])
        counts = {key: _number(item.get(key), integer=True) for key in ("files", "indexed_files", "symbols")}
        if counts["indexed_files"] > counts["files"]:
            raise ValueError("Invalid understanding capability counts")
        result["nodes"].append({"capability_id": item["capability_id"], "kind": "capability", **counts})
    pairs = set()
    for item in relations:
        if (not isinstance(item, dict)
                or any(not isinstance(item.get(key), str) or item[key] not in known for key in ("source", "target"))
                or item["source"] == item["target"] or (item["source"], item["target"]) in pairs
                or not isinstance(item.get("kind"), str) or item["kind"] != "related"
                or not isinstance(item.get("evidence"), str) or item["evidence"] != "extracted"
                or not isinstance(item.get("counts"), dict) or not item["counts"]
                or any(not isinstance(key, str) or key not in _EDGE_KINDS for key in item["counts"])):
            raise ValueError("Invalid understanding relationship")
        pairs.add((item["source"], item["target"]))
        counts = {key: _number(item["counts"][key], integer=True) for key in _EDGE_KINDS if key in item["counts"]}
        origin = {key: _number(item.get(key), integer=True) for key in ("from_init", "modules")}
        # A kind without a reference is not listed, and no more references are written in an
        # __init__.py, or import a whole module, than there are.
        if not all(counts.values()) or max(origin.values()) > sum(counts.values()):
            raise ValueError("Invalid understanding relationship counts")
        result["relations"].append({"source": item["source"], "target": item["target"], "kind": "related",
                                    "evidence": "extracted", "counts": counts, **origin})
    coverage = raw.get("coverage")
    if not isinstance(coverage, dict):
        raise ValueError("Invalid understanding coverage")
    result["coverage"] = {key: _number(coverage.get(key), integer=True)
                          for key in ("source_files", "mapped_source_files", "unmapped_source_files", "unindexed_source_files")}
    if (result["coverage"]["mapped_source_files"] + result["coverage"]["unmapped_source_files"] != result["coverage"]["source_files"]
            or result["coverage"]["unindexed_source_files"] > result["coverage"]["source_files"]):
        raise ValueError("Inconsistent understanding coverage")
    diagnostics = raw.get("diagnostics", [])
    if not isinstance(diagnostics, list):
        raise ValueError("Invalid understanding diagnostics")
    result["diagnostic_count"] = (len(diagnostics) if "diagnostics" in raw
                                  else _number(raw.get("diagnostic_count", 0), integer=True))
    return result


# What a page is given of a scope check (scope_check.py): which sources it was made from, its classes
# with their counts, which of them would hold a submission back, and under which switch a review
# runs. Every count is copied by its name; a class or a count that is not named here, and everything
# else a report holds (files, lines, symbols, the calls an import runs, the words of a remedy, why a
# check could not be made, a submission's written reason), never reaches a page.
_SCOPE_COUNTS = {
    "kept_uses_removed": ("pairs", "guarded_pairs", "sites"),
    "init_imports_removed_module": ("imports",),
    "init_reexports_removed": ("pairs",),
    "runs_at_import": ("imports", "with_registrations", "calls"),
    "undeclared_dependencies": ("pairs",),
    "interface_gaps": ("capabilities", "symbols"),
    "hints": ("pairs", "pairs_without_fact"),
    "unreachable_resources": ("files", "named", "named_by_name"),
}
# A count the check got later: a record written before it has none, and says by that what the count was then
# (every pair was counted among ``pairs``; none was told apart as guarded).
_SCOPE_LATER = {"guarded_pairs": 0}
_SCOPE_BLOCKING = ("kept_uses_removed", "bind_missing")  # scope_check.BLOCKING; a test holds the two together
_SCOPE_MODES = ("report", "block")
# The words a check says beside its counts, each one of a list: which index it read or why it read none
# (scope_check.index_state), whether the readiness audit was run, and what the audit of each job found.
# A word that is none of these is refused, like a count that is no number: a word is text.
# Why an index was not read is the bind's word for it (understanding.index_refusal), so the list is the bind's.
_SCOPE_INDEX = ("read", "none", "index_missing", "index_unreadable", "index_version_mismatch", "index_not_current",
                "index_empty", "index_too_large")
_SCOPE_READINESS = {"status": ("run", "not_run"), "main": ("ready", "blocked", "unavailable"),
                    "draft": ("ready", "blocked", "unavailable")}


def _public_scope_check(raw):
    """A scope check as a page may hold it: classes and counts, by name.

    ``raw`` is what stands beside a plan under ``scope_check``: a report or the receipt of one
    (both carry ``counts``), the projection scope_check.public makes, or this function's own
    result, each optionally with the review's switch (``mode``). A check that could not be made is
    {"status": "unavailable"}, without its reason. Anything that is none of these is refused.
    What this returns passes again unchanged."""
    if not isinstance(raw, dict) or raw.get("operation") != "scope_check":
        raise ValueError("Invalid scope check in nanolize view")
    mode = {"mode": raw["mode"]} if isinstance(raw.get("mode"), str) and raw["mode"] in _SCOPE_MODES else {}
    result = {"schema_version": 1, "operation": "scope_check", **mode}
    counts = raw.get("classes") if "classes" in raw else raw.get("counts")
    if counts is None and raw.get("status") == "unavailable":
        return {**result, "status": "unavailable"}
    index = raw.get("index")
    if not isinstance(counts, dict) or not isinstance(index, str) or index not in _SCOPE_INDEX:
        raise ValueError("Invalid scope check in nanolize view")
    classes = {}
    for name, keys in _SCOPE_COUNTS.items():
        held = counts.get(name)
        if not isinstance(held, dict):
            raise ValueError("Invalid scope check counts in nanolize view")
        classes[name] = {key: _number(held.get(key, _SCOPE_LATER.get(key)), integer=True) for key in keys}
    readiness, bound = counts.get("readiness"), counts.get("bind_missing")
    if (not isinstance(readiness, dict) or not isinstance(bound, dict) or type(bound.get("holds")) is not bool
            or any(key in readiness and (not isinstance(readiness[key], str) or readiness[key] not in words)
                   for key, words in _SCOPE_READINESS.items())):
        raise ValueError("Invalid scope check counts in nanolize view")
    classes["readiness"] = {key: readiness[key] for key in _SCOPE_READINESS if key in readiness}
    classes["readiness"].setdefault("status", "not_run")
    classes["bind_missing"] = {"holds": bound["holds"]}
    without = raw.get("without_index") if isinstance(raw.get("without_index"), dict) else {}
    known = (*_SCOPE_COUNTS, "readiness", "bind_missing")
    lists = {key: [name for name in known if name in (without.get(key) if isinstance(without.get(key), list) else [])]
             for key in ("missing", "reduced")}
    # Which classes would hold a submission back: said by the counts themselves, never taken on trust.
    blocking = [name for name in _SCOPE_BLOCKING
                if (classes[name]["holds"] if name == "bind_missing" else classes[name]["pairs"] > 0)]
    return {**result, "status": "checked", "index": index, "without_index": lists, "classes": classes, "blocking": blocking}


def _public_measurement(raw, source_inventory, carry):
    """Publish deterministic per-file counts, never private exclusions or diagnostics.

    code_size.validate_measurement checks the frozen policy, per-file counts and totals. Excluded
    files and warnings stay private, so they are neither published nor checked here, except the
    files the owner has carried: they are source on neither side of the comparison, so a complete
    measurement is the measured source files and the carried ones, and the view says which they
    are (path, hash, bytes). ``carry`` is the manifest's list of them, the owner's choice: the
    carried files are exactly those, so neither a measured file nor a file of nothing can be
    passed off as one. A public measurement passes again unchanged.
    """
    from .code_size import TOKENIZER, validate_measurement
    if not isinstance(raw, dict) or not isinstance(raw.get("excluded_files", {}), dict):
        raise ValueError("Invalid frozen code token measurement")
    if (not isinstance(carry, list) or len(set(map(str, carry))) != len(carry)
            or not all(_relative_path(name) for name in carry)):
        raise ValueError("Invalid carry list in nanolize view")
    carried = {name: entry for name, entry in raw.get("excluded_files", {}).items()
               if isinstance(entry, dict) and entry.get("category") == "carried"}
    validate_measurement({**raw, "excluded_files": carried, "warnings": []})
    if set(carried) & set(raw["inventory"]):
        raise ValueError("Code token measurement lists a file as both measured and carried")
    if set(carried) != set(carry):
        raise ValueError("Code token measurement and the manifest's carry list name different carried files")
    carried = {name: {key: entry[key] for key in ("category", "sha256", "bytes")} for name, entry in carried.items()}
    for name, entry in carried.items():
        if not _relative_path(name):
            raise ValueError("Invalid carried file in code token measurement")
        if source_inventory.get(name, entry).get("sha256", entry["sha256"]) != entry["sha256"]:
            raise ValueError("Carried file differs from source mapping")
    inventory = {}
    for name, entry in raw["inventory"].items():
        if not _relative_path(name):
            raise ValueError("Invalid code token inventory")
        inventory[name] = {key: entry[key] for key in ("tokens", "lines", "bytes", "category", "sha256")}
        if entry["category"] == "source":
            original = source_inventory.get(name)
            if (original is None or original["lines"] != entry["lines"]
                    or original.get("sha256", entry["sha256"]) != entry["sha256"]):
                raise ValueError("Code token inventory differs from source mapping")
        elif name in source_inventory:
            raise ValueError("Code token source and configuration inventories overlap")
    sources = {name for name, entry in inventory.items() if entry["category"] == "source"}
    if raw["complete"] and sources | (set(carried) & set(source_inventory)) != set(source_inventory):
        raise ValueError("Complete code token measurement omits source files")
    return {"schema_version": 1, "metric": "tokens", "tokenizer": dict(TOKENIZER), "inventory": inventory,
            **({"excluded_files": carried} if carried else {}),
            **{key: raw[key] for key in ("source_tokens", "configuration_tokens", "total_tokens")}, "complete": raw["complete"],
            "warnings": [] if raw["complete"] else ["Code token measurement is incomplete; shown values are subtotals."]}


def _carried_summary(carried, counted, published):
    """How much a plan carries, as the pages' data says it: the carried ``files`` and their
    ``bytes`` (from the measurement's own entries) and, when it is known, the ``tokens`` the size
    comparison therefore leaves out with the ``counted_files`` they were counted in (a carried
    file that is not text has none). ``counted`` is code_size.carried_tokens' count of the files
    themselves; without it the numbers of an already published view (``published``) stand when
    they are numbers of the same files."""
    summary = {"files": len(carried), "bytes": sum(entry["bytes"] for entry in carried.values())}
    if counted is None and isinstance(published, dict) and all(
            published.get(key) == value for key, value in summary.items()):
        counted = {"tokens": published.get("tokens"), "files": published.get("counted_files")}
    if isinstance(counted, dict) and "tokens" in counted and counted["tokens"] is not None:
        tokens, files = _number(counted.get("tokens"), integer=True), _number(counted.get("files"), integer=True)
        if files > summary["files"]:
            raise ValueError("Carried token count names more files than are carried")
        summary.update(tokens=tokens, counted_files=files)
    return summary


MAX_CARRY_CANDIDATES = 200  # keep_rule.MAX_CANDIDATES: the groups a page is given
MAX_HINT = 240  # keep_rule.MAX_EVIDENCE: the characters of a candidate's hint


def _code(value):
    if not isinstance(value, str) or not _CODE.fullmatch(value):
        raise ValueError("Invalid code in nanolize view")
    return value


def _carried_reasons(raw, known, carried):
    """What a view says of the carried files beside their count (capabilities.carried_overview, or
    this function's own answer in a view that is published again): ``selected``, what the
    selection the page opens with carries, in numbers, capability ids and reason codes;
    ``by_file``, the tokens of each carried file; ``reasons``, the reason code of each declared
    capability. With them a page says how much of the source is kept and why, and counts it
    again for another selection. Before, a view that was published dropped all three, so a
    review page behind the gateway knew a kept file only as one that costs nothing.

    Only what the view can hold to its own lists: a path is one of ``carried`` (the files the
    measurement leaves out as carried), a capability one of ``known``, a reason a code. No note:
    those are the owner's own words. Anything else is refused like the rest of a view."""
    if not isinstance(raw, dict):
        return {}
    found = {}
    selected = raw.get("selected")
    if isinstance(selected, dict):
        shown = {key: _number(selected[key], integer=key in ("files", "tokens", "counted_files", "files_without_reason"))
                 for key in ("files", "tokens", "counted_files", "files_without_reason", "share_of_source",
                             "repository_floor_percent", "repository_percent_at_target") if selected.get(key) is not None}
        if isinstance(selected.get("capabilities"), list):
            shown["capabilities"] = [
                {"capability": _id_list([entry.get("capability")], known)[0], "reason": _code(entry.get("reason")),
                 **({"cause": _code(entry["cause"])} if "cause" in entry else {})}
                for entry in selected["capabilities"] if isinstance(entry, dict)]
        shown.update({key: _id_list(selected[key], known) for key in ("without_valid_test", "by_choice", "by_rule", "for_scope")
                      if key in selected})
        if isinstance(selected.get("by_reason"), dict):
            shown["by_reason"] = {_code(reason): {key: _number(entry.get(key), integer=True) for key in ("files", "tokens")}
                                  for reason, entry in selected["by_reason"].items() if isinstance(entry, dict)}
        if isinstance(selected.get("left_out"), dict):
            shown["left_out"] = {"files": _number(selected["left_out"].get("files"), integer=True),
                                 "capabilities": _id_list(selected["left_out"].get("capabilities"), known),
                                 **({"tokens": _number(selected["left_out"]["tokens"], integer=True)}
                                    if "tokens" in selected["left_out"] else {})}
        found["selected"] = shown
    if isinstance(raw.get("by_file"), dict):
        if any(path not in carried for path in raw["by_file"]):
            raise ValueError("A carried file's tokens are given for a file the view does not carry")
        found["by_file"] = {path: _number(tokens, integer=True) for path, tokens in sorted(raw["by_file"].items())}
    if isinstance(raw.get("reasons"), dict):
        found["reasons"] = {_id_list([name], known)[0]: _code(reason) for name, reason in sorted(raw["reasons"].items())}
    return found


def _carry_candidates(raw, known):
    """What else of the original could be kept, as a page is given it (keep_rule.candidates, a
    conversion's report): each group with the ``paths`` to give under ``carry=``, its ``files``
    and ``tokens``, its ``kind`` (a code), ``by_rule``, the ``capabilities`` that own a file of
    it and its ``hint``. A path is one of the repository, written from its top; a group with any
    other path is refused. The hint is the rule's own sentence about what it read (a declared
    input, a share, a decorator's name): a local path in it is taken out, as in every text of a
    view. An entry that is no group (the plain paths of an earlier report) is left out, as the
    page leaves it out. At most MAX_CARRY_CANDIDATES."""
    found = []
    for entry in raw if isinstance(raw, list) else ():
        if not isinstance(entry, dict):
            continue
        paths = entry.get("paths")
        if not isinstance(paths, list) or not paths or not all(_relative_path(path) for path in paths):
            raise ValueError("A candidate to keep names a path that is none of the repository")
        if not isinstance(entry.get("by_rule"), bool):
            raise ValueError("Invalid candidate to keep in nanolize view")
        found.append({"paths": list(paths), "files": _number(entry.get("files"), integer=True),
                      "tokens": _number(entry.get("tokens"), integer=True), "kind": _code(entry.get("kind")),
                      "by_rule": entry["by_rule"], "capabilities": _id_list(entry.get("capabilities"), known),
                      "hint": _text(entry.get("hint", ""))[:MAX_HINT]})
    return found[:MAX_CARRY_CANDIDATES]


def _dropped_capabilities(raw, known):
    """The capabilities a host left out before the review because nothing here can verify them
    (the manifest's ``dropped_capabilities``, or capabilities.dropped_report's entries): each
    with its ``reason`` and, where the entry has them, its ``group``, ``when``, ``files`` and
    ``tokens``. A page says them apart from what its reader deselects, and counts the files and
    tokens from the plan where an entry has none. No note: those are the host's own words."""
    found = []
    for entry in raw if isinstance(raw, list) else ():
        if not isinstance(entry, dict):
            raise ValueError("Invalid dropped capability in nanolize view")
        found.append({"capability": _id_list([entry.get("capability")], known)[0], "reason": _code(entry.get("reason")),
                      **{key: _code(entry[key]) for key in ("group", "when") if key in entry},
                      **{key: _number(entry[key], integer=True) for key in ("files", "tokens") if key in entry}})
    return found


def _public_plan(raw, carried_tokens=None):
    """The public view of a plan. ``carried_tokens`` (code_size.carried_tokens, counted by a caller
    that has the files) says how many tokens the carried files hold; the view never reads a file."""
    if raw.get("schema_version") != 1 or type(raw.get("schema_version")) is not int:
        raise ValueError("Unsupported nanolize plan schema")
    if raw.get("operation") != "capability_plan":
        raise ValueError("Expected a capability_plan view")
    digest = raw.get("manifest_sha256")
    if not isinstance(digest, str) or not _HASH.fullmatch(digest):
        raise ValueError("nanolize view has no original manifest hash")
    inventory = raw.get("inventory")
    if not isinstance(inventory, dict):
        raise ValueError("nanolize view has no source inventory")
    public_inventory = {}
    for path, facts in inventory.items():
        if not _relative_path(path) or not isinstance(facts, dict):
            raise ValueError("Source inventory must contain repository-relative paths")
        public_inventory[path] = {"lines": _number(facts.get("lines"), integer=True)}
        if isinstance(facts.get("sha256"), str) and _HASH.fullmatch(facts["sha256"]):
            public_inventory[path]["sha256"] = facts["sha256"]
    # The files the owner has carried, by the manifest's own list: published beside the measurement they are left out of.
    carry = raw["manifest"].get("carry", []) if isinstance(raw.get("manifest"), dict) else []
    measurement = (_public_measurement(raw["size_measurement"], public_inventory, carry)
                   if "size_measurement" in raw else None)
    if measurement is None and carry:
        raise ValueError("A manifest's carry needs the code token measurement that leaves the files out")
    capabilities = raw.get("capabilities")
    if not isinstance(capabilities, list) or not 1 <= len(capabilities) <= MAX_CAPABILITIES:
        raise ValueError("Invalid capability tree in nanolize view")
    known = set()
    for node in capabilities:
        if (
            not isinstance(node, dict)
            or not isinstance(node.get("id"), str)
            or not _ID.fullmatch(node["id"])
        ):
            raise ValueError("Invalid capability identifier in nanolize view")
        if node["id"] in known:
            raise ValueError("Duplicate capability identifier in nanolize view")
        known.add(node["id"])
    clean = []
    for node in capabilities:
        parent = node.get("parent")
        if parent is not None and (not isinstance(parent, str) or parent not in known):
            raise ValueError("Invalid capability parent in nanolize view")
        required = node.get("required", False)
        if type(required) is not bool:
            raise ValueError("Invalid core lock in nanolize view")
        mapped = node.get("files", [])
        if not isinstance(mapped, list) or any(
            not isinstance(path, str) or path not in public_inventory for path in mapped
        ):
            raise ValueError("Invalid capability source mapping in nanolize view")
        paths, evidence = node.get("paths", []), node.get("evidence", [])
        if not isinstance(paths, list) or not isinstance(evidence, list):
            raise ValueError("Invalid capability evidence in nanolize view")
        mapped = list(dict.fromkeys(mapped))
        clean.append(
            {
                "id": node["id"],
                "label": _text(node.get("label")),
                "parent": parent,
                "required": required,
                "description": _text(node.get("description", "")),
                "paths": [path for path in paths if _relative_path(path, allow_root=True)],
                "depends_on": _id_list(node.get("depends_on", []), known),
                "evidence": [path for path in evidence if _relative_path(path)],
                "files": mapped,
                "own_lines": sum(public_inventory[path]["lines"] for path in mapped),
            }
        )
        if measurement:
            clean[-1]["own_tokens"] = sum(measurement["inventory"][name]["tokens"] for name in mapped if name in measurement["inventory"])
        if "features" in node:
            clean[-1]["features"] = [{**item, "label": _text(item["label"]), "description": _text(item["description"])}
                                     for item in _features(node["features"])]
        if node.get("surface") in ("external", "internal"):
            # A graph-contract manifest: whether the capability's interface is fixed, and its entries.
            clean[-1]["surface"] = node["surface"]
            entries = node.get("interface", [])
            if isinstance(entries, list) and entries:
                clean[-1]["interface"] = [_text(entry) for entry in entries if isinstance(entry, str)]
                if node.get("interface_proposed") is True:
                    # The entries are a proposal without evidence that a conversion was asked to accept
                    # (graph_contract.propose): the page says so beside them.
                    clean[-1]["interface_proposed"] = True
    if sum(len(node.get("features", [])) for node in clean) > MAX_FEATURES:
        raise ValueError("Too many functional descriptions in nanolize view")
    by_id = {node["id"]: node for node in clean}
    for node in clean:
        chain, parent = {node["id"]}, node["parent"]
        while parent is not None:
            if parent in chain:
                raise ValueError("Capability hierarchy contains a cycle")
            chain.add(parent)
            parent = by_id[parent]["parent"]
        node["depth"] = len(chain) - 1
    if not any(node["required"] for node in clean):
        raise ValueError("Capability tree has no required core")

    def path_list(value):
        if not isinstance(value, list) or any(
            not isinstance(path, str) or path not in public_inventory for path in value
        ):
            raise ValueError("Invalid source selection in nanolize view")
        return list(dict.fromkeys(value))

    def selection(value):
        if not isinstance(value, dict):
            raise ValueError("Invalid selection in nanolize view")
        result = {key: _id_list(value.get(key), known) for key in ["kept", "removed"]}
        result["retained_files"] = path_list(value.get("retained_files"))
        for key in ["source_lines", "source_files"]:
            result[key] = _number(value.get(key), integer=True)
        result["retained_percent"] = _number(value.get("retained_percent"))
        if measurement:
            source_tokens = sum(measurement["inventory"][name]["tokens"] for name in result["retained_files"] if name in measurement["inventory"])
            counts = {"source_tokens": source_tokens, "configuration_tokens": measurement["configuration_tokens"],
                      "total_tokens": source_tokens + measurement["configuration_tokens"]}
            if any(_number(value.get(key), integer=True) != expected for key, expected in counts.items()):
                raise ValueError("Selection token totals differ from mapped source and protected configuration")
            expected = 100 * counts["total_tokens"] / measurement["total_tokens"] if measurement["total_tokens"] else 100
            if not math.isclose(result["retained_percent"], expected, abs_tol=1e-8):
                raise ValueError("Selection retention uses a different token denominator")
            result.update(counts)
            result["source_retained_percent"] = _number(value.get("source_retained_percent"))
        if "step" in value:
            result["step"] = _number(value["step"], integer=True)
        if "removed_now" in value:
            result["removed_now"] = _id_list(value["removed_now"], known)
        # Reasons may contain diagnostic text and local paths; do not copy them.
        result["reason"] = "Published capability selection"
        return result

    manifest = raw.get("manifest")
    if not isinstance(manifest, dict):
        raise ValueError("nanolize view has no capability manifest")
    checks = _public_checks(manifest.get("checks", []), known)
    if raw.get("mode") != "rewrite" or raw.get("scope_policy") != "explicit":
        raise ValueError("nanolize view is not a current rewrite plan with an explicit scope")
    public = {
        "schema_version": 1,
        "operation": "capability_plan",
        "mode": "rewrite",
        "scope_policy": "explicit",
        "status": "rewrite_planned",
        "name": _text(raw.get("name")),
        "goal": _text(raw.get("goal")),
        "complete": raw.get("complete") is True,
        "warnings": [],
        "limitations": list(_PUBLIC_NOTES),
        "manifest_sha256": digest,
        "inventory": public_inventory,
        "capabilities": clean,
        "baseline": {
            "source_lines": sum(facts["lines"] for facts in public_inventory.values()),
            "source_files": len(public_inventory),
        },
        "protected_files": path_list(raw.get("protected_files", [])),
        "retain_percent": _number(raw.get("retain_percent")),
        "locked": _id_list(raw.get("locked", []), known),
        "excluded": _id_list(raw.get("excluded", []), known),
        "selection": selection(raw.get("selection")),
        "unverified_capabilities": _id_list(raw.get("unverified_capabilities", []), known),
    }
    if manifest.get("original_checks"):
        # The original checks that did not stay in acceptance as written (original_checks), so that the
        # review shows them before anything is submitted: by alias, with their capabilities and their
        # test functions as numbers, and for each number what the conversion decided: a criterion
        # again, to be migrated, set aside, or left with its check (original_checks.review). A page
        # then says what will really stay unverified, counts a test that two checks name once, and
        # counts the criteria within the selection it shows.
        # Names of checks and tests are not published.
        from . import original_checks
        shown = original_checks.review(manifest["original_checks"], manifest.get("checks", []))
    elif "original_checks" in raw:  # a published plan read back: the same view, checked
        from . import original_checks
        shown = original_checks.published(raw["original_checks"], raw.get("original_tests", []),
                                          raw.get("original_runs"), raw.get("original_runners"))
    else:
        shown = None
    if shown:
        public["original_checks"] = [{**item, "capabilities": _id_list(item["capabilities"], known)}
                                     for item in shown["checks"]]
        public["original_tests"] = shown["tests"]
        if "runs" in shown:
            # For a test that is a criterion again, the check that runs it, by what a page needs of it to
            # count within a selection: the capabilities it declares, and whether it leaves with them.
            public["original_runs"] = shown["runs"]
            public["original_runners"] = [{"capabilities": _id_list(item["capabilities"], known),
                                           "recovered": item["recovered"]} for item in shown["runners"]]
    if measurement:
        public["size_measurement"] = measurement
        public["baseline"].update({key: measurement[key] for key in ("source_tokens", "configuration_tokens", "total_tokens", "tokenizer", "metric", "complete")})
        public["protected_configuration_files"] = sorted(name for name, entry in measurement["inventory"].items() if entry["category"] == "configuration")
        public["complete"] &= measurement["complete"]
        if measurement.get("excluded_files"):
            # How many files are carried and how many tokens the comparison therefore does not count.
            public["carried_files"] = _carried_summary(measurement["excluded_files"], carried_tokens, raw.get("carried_files"))
            public["carried_files"].update(_carried_reasons(raw.get("carried_files"), known, set(measurement["excluded_files"])))
    if public["retain_percent"] > 100:
        raise ValueError("Invalid retention budget in nanolize view")
    kept, removed = set(public["selection"]["kept"]), set(public["selection"]["removed"])
    if public["retain_percent"] <= 0 or kept & removed or kept | removed != known:
        raise ValueError("Rewrite views need a valid scope partition and a positive source target")
    public["source_budget"] = {
        "kind": "rewrite_target", "target_percent": public["retain_percent"],
        "target_lines": public["baseline"]["source_lines"] * public["retain_percent"] / 100,
        "actual_lines": None,
    }
    if "policy" in raw.get("source_budget", {}):
        if raw["source_budget"]["policy"] != "advisory":
            raise ValueError("Invalid size target policy in nanolize view")
        public["source_budget"]["policy"] = "advisory"
    if measurement:
        public.setdefault("source_budget", {"kind": "selection_estimate", "target_percent": public["retain_percent"]}).update(metric="tokens", tokenizer=measurement["tokenizer"],
            baseline_tokens=measurement["total_tokens"], target_tokens=math.floor(measurement["total_tokens"] * public["retain_percent"] / 100),
            estimate_only=True)
    stages = raw.get("steps", [])
    if not isinstance(stages, list) or len(stages) > MAX_CAPABILITIES + 1:
        raise ValueError("Invalid planning stages in nanolize view")
    public["steps"] = [selection(stage) for stage in stages]
    minimum = raw.get("minimum")
    if isinstance(minimum, dict):
        public["minimum"] = {
            "kept": _id_list(minimum.get("kept"), known),
            "source_lines": _number(minimum.get("source_lines"), integer=True),
            "retained_percent": _number(minimum.get("retained_percent")),
        }
        if measurement:
            public["minimum"].update({key: _number(minimum.get(key), integer=key != "source_retained_percent")
                                     for key in ("source_tokens", "configuration_tokens", "total_tokens", "source_retained_percent")})
    public["checks"] = _scope(checks, set(public["selection"]["kept"]))
    public["manifest"] = {
        "schema_version": 1,
        "name": public["name"],
        "goal": public["goal"],
        "capabilities": [
            {
                key: node[key]
                for key in [
                    "id",
                    "label",
                    "parent",
                    "required",
                    "description",
                    "paths",
                    "depends_on",
                    "evidence",
                    *(["features"] if "features" in node else []),
                    *(key for key in ("surface", "interface", "interface_proposed") if key in node),
                ]
            }
            for node in clean
        ],
        "checks": checks,
        **({"carry": sorted(carry)} if carry else {}),
    }
    if "understanding" in manifest:
        if raw.get("understanding", manifest["understanding"]) != manifest["understanding"]:
            raise ValueError("Understanding graph differs from the reviewed manifest")
        understanding = _public_understanding(manifest["understanding"], known)
        public["understanding"] = understanding
        public["manifest"]["understanding"] = understanding
    if isinstance(raw.get("git_head"), str) and re.fullmatch(
        r"[a-fA-F0-9]{40,64}", raw["git_head"]
    ):
        public["git_head"] = raw["git_head"]
    if "scope_check" in raw:
        # Beside the plan, not part of it (capability_verification.PRESENTATION): in classes and counts.
        public["scope_check"] = _public_scope_check(raw["scope_check"])
    # What a page says before a Submit of what else could be kept and of what this edition leaves out because
    # nothing here can verify it: beside the plan too. Before, a view dropped both.
    could_keep = _carry_candidates(raw.get("carry_candidates"), known)
    if could_keep:
        public["carry_candidates"] = could_keep
    # Each carried file with why it is kept by itself (a conversion's report, capabilities.carried_overview):
    # of the files the view carries, a reason code and a count of tokens.
    said = raw["carried"].get("files") if isinstance(raw.get("carried"), dict) else None
    said = [{"path": entry["path"], **({"tokens": _number(entry["tokens"], integer=True)} if "tokens" in entry else {}),
             **({key: _code(entry[key]) for key in ("reason", "cause") if key in entry})}
            for entry in said if isinstance(entry, dict) and entry.get("path") in carry] if isinstance(said, list) else []
    if said:
        public["carried"] = {"files": said}
    # As the plan counts the ones its selection leaves out (with their files and tokens), and after them the
    # manifest's other entries: a capability the host listed and the plan's selection keeps (a review opened
    # with every feature). A page needs those to open with them unticked; which of them are out is its
    # selection's to say, and it lists only those.
    dropped = _dropped_capabilities(raw.get("dropped_capabilities"), known)
    counted = {entry["capability"] for entry in dropped}
    dropped += [entry for entry in _dropped_capabilities(manifest.get("dropped_capabilities"), known)
                if entry["capability"] not in counted]
    if dropped:
        public["dropped_capabilities"] = dropped
    return public


# For each reason a retained check is no criterion (repair_policy.NOT_CRITERIA), the statuses a comparison
# leaves such a check in: what repair_policy.not_criterion asks of a comparison before it gives the reason
# and, for a check that could not run here, the status capability_verification gives a check that did not
# run on the original. A page's mark on a check counts in these statuses and in no other (the suite derives
# this table from those two functions). None of them is regressed, failed or not_run.
_LEFT_IN = {"failed_on_original": ("preexisting_failure", "fixed_baseline_failure"),
            "flaky_on_original": ("unverified",), "unstable_output_on_original": ("unverified",),
            "unstable_cases_on_original": ("unverified",), "excluded_cannot_run_here": ("unverified",),
            "fails_in_scope_baseline": ("unverified",), "tree_dependent_output": ("unverified",)}
# The reasons that leave a check a criterion (the original's output is unstable, or differs with the tree it
# runs in): judged by its exit status and cases, it counts as passed
# where the comparison lists it so (repair_policy.criteria). Under every other reason a check is none.
_BY_EXIT_STATUS = BY_EXIT_STATUS


def _retained(raw):
    """The retained checks a record holds a record of."""
    checks = raw["checks"] if isinstance(raw.get("checks"), list) else []
    return [check for check in checks if isinstance(check, dict) and check.get("scope") == "retained"]


def _carries_its_evidence(raw):
    """Whether a record carries what its job judged its candidate by: the plan it was made for,
    and for every retained check its runs on the original and on the candidate. A job's own
    record does (a comparison, as the owner's result page holds it). A page that is already
    public does not: a report site's page and a public preview hold the projection this module
    writes, and neither the plan nor a check's runs are published. What a record is held to
    follows from this, from what it carries, and never from anything it says of itself."""
    own = raw.get("plan")
    return (isinstance(own, dict) and isinstance(own.get("manifest"), dict)
            and all(isinstance(check.get(run), dict) for check in _retained(raw) for run in ("baseline", "current")))


def _accepted(raw):
    """Whether a record's evidence bears the behavior acceptance its progress states.

    A record that carries what its job judged by (_carries_its_evidence) is held to the job's own
    rule, rewrite_stages.checks_accepted, in which a job's acceptance of a candidate's checks ends
    (execution._repair_decision; job_tools.acceptance.evaluate_acceptance, which calls it as it
    is called here), so that a report is never accepted where its job is not.
    What that rule reads: the comparison's status and scope; each retained check's status and its
    two runs; the stability the baseline recorded of a check, and its mark of an output that
    differs with the tree; the record's issues (a frozen input
    that changed makes every result unsafe; an issue of the baseline that names a check as flaky,
    of unstable output or of such an output); its ``not_criteria`` list, for those facts alone, where a
    record that dropped the stability or the mark keeps them (repair_policy.classify_verification_failures); and the
    installation's status. So a check the original itself fails, or could not run here, is no
    criterion by its run on the original and by nothing else, and a check the original did not
    pass the same way twice is none by the record's word for it, whatever the candidate did. No
    mark on a check is read (``criterion``, ``not_criterion``). Not in the record are the owner's
    delivery checks, which the job's acceptance of its comparison takes as passed too. A view
    may carry anything where a record belongs: an entry that is no record names no check and is
    not read, and evidence that still cannot be read bears nothing, whatever reading it raises:
    also arithmetic (a run that timed out under a limit of more seconds than a number holds made
    the job's classification raise OverflowError, where a report has to be refused).

    Any other record is read as a page that is already public (_published_accepted), which can
    be previewed again. The job's rule cannot be asked of it: it would find every check unobserved
    on the original. A private record that lacks its plan or a run is read the same way and gains
    nothing by it: a page is held to what every record was held to before the job's rule was
    asked, each check by its status, and the one thing that sets a check aside there is a mark
    that only a projection has."""
    if not _carries_its_evidence(raw):
        return _published_accepted(raw, _retained(raw))
    from .rewrite_stages import checks_accepted
    evidence = {**raw, **{key: [item for item in (raw[key] if isinstance(raw.get(key), list) else []) if isinstance(item, dict)]
                          for key in ("checks", "issues", "not_criteria")}}
    installation = raw.get("installation_evidence")
    try:
        return checks_accepted(raw["plan"], evidence, True,
                               {"status": installation.get("status") if isinstance(installation, dict) else "not_configured"})
    except (ArithmeticError, AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


def _marked(check):
    """Why a page's check is no criterion, by the mark the page has on it (``not_criterion``), or
    None: the mark counts only in a status that a comparison leaves a check of that reason in
    (_LEFT_IN). With any other status it says something no comparison says ("regressed" beside
    "the original itself does not pass this check"), and the check is read as one without a mark."""
    mark = check.get("not_criterion")
    return mark if isinstance(mark, str) and check.get("status") in _LEFT_IN.get(mark, ()) else None


def _published_accepted(raw, retained):
    """Whether a page that is already public bears the behavior acceptance it states, by what it
    publishes: a full comparison that ended checks_passed, with at least one retained check that
    is a criterion and every criterion passed. This is the rule every record was held to before
    reports were held to the job's own, with one thing added: a check that the page marks as no
    criterion (``not_criterion``, which the projection writes for a check its job set aside, and
    the report page shows as "Criterion: no") is set aside here as the job set it aside, and one
    it marks as judged by its exit status counts as the job counted it. The mark counts only
    where the check's status is one a comparison leaves such a check in (_marked). Without the
    addition, the report page of a job that accepted its candidate beside a check the original
    fails could not be previewed. Nothing else is asked less: a check that regressed, failed or
    did not run refuses a page that states acceptance, with a mark on it as without one, and so
    does a page on which every check is set aside. A record's ``not_criteria`` list is no page's
    mark and is not read here."""
    if raw.get("status") != "checks_passed" or raw.get("verification_scope") == "targeted":
        return False
    judged = [check.get("status") == "passed" or why in _BY_EXIT_STATUS
              for check, why in ((check, _marked(check)) for check in retained) if why is None or why in _BY_EXIT_STATUS]
    return bool(judged) and all(judged)


def _public_verification(raw, plan):
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("Invalid verification summary in nanolize view")
    known = {node["id"] for node in plan["capabilities"]}
    names = {check["name"] for check in plan["manifest"]["checks"]}
    result = {
        "limitations": ["Only summary results are published; captured command output is omitted."]
    }
    if isinstance(raw.get("status"), str) and raw["status"] in _STATUSES | {
        "checks_passed",
        "baseline_captured",
    }:
        result["status"] = raw["status"]
    if isinstance(raw.get("tests"), dict):
        result["tests"] = {
            key: _number(raw["tests"].get(key, 0), integer=True)
            for key in [
                "original_total",
                "retained",
                "retired",
                "needs_adaptation",
                "adapted",
                "contract",
                "passed",
                "failed",
                "fixed_baseline_failure",
                "not_run",
            ]
        }
    result["capability_results"] = []
    capabilities, checks = raw.get("capability_results", []), raw.get("checks", [])
    if not isinstance(capabilities, list) or not isinstance(checks, list):
        raise ValueError("Invalid verification result lists in nanolize view")
    for capability in capabilities:
        if (
            not isinstance(capability, dict)
            or not isinstance(capability.get("id"), str)
            or capability["id"] not in known
        ):
            continue
        mapped_checks = capability.get("checks", [])
        if not isinstance(mapped_checks, list):
            raise ValueError("Invalid capability check names in nanolize view")
        result["capability_results"].append(
            {
                "id": capability["id"],
                "status": capability["status"]
                if isinstance(capability.get("status"), str) and capability["status"] in _STATUSES
                else "unverified",
                "checks": [
                    name for name in mapped_checks if isinstance(name, str) and name in names
                ],
            }
        )
        for key, permitted in [
            ("check_status", _STATUSES),
            ("baseline_status", {"passed", "failed", "partial", "not_run", "out_of_scope"}),
            ("candidate_status", {"passed", "failed", "partial", "not_run", "out_of_scope"}),
        ]:
            if isinstance(capability.get(key), str) and capability[key] in permitted:
                result["capability_results"][-1][key] = capability[key]
    result["checks"] = []
    # Why a retained check is no criterion of the candidate, as the report lists it (not_criteria): a page
    # says it beside a result that is no pass. A code of repair_policy.NOT_CRITERIA, never text.
    listed = raw["not_criteria"] if isinstance(raw.get("not_criteria"), list) else []
    aside = {item["name"]: item.get("reason") for item in listed
             if isinstance(item, dict) and isinstance(item.get("name"), str)}
    # A page that is already public says it on the check itself (not_criterion), and there the mark alone is
    # read, as the rule a page is held to reads it (_published_accepted): a page is published with what it
    # was accepted by, and the projection reads what it writes. A list on a page is not the page's word.
    # On a record that carries its job's evidence the list is read and no mark is. Either is published
    # only where it counts (_marked): no page says "no criterion" beside a status no comparison leaves
    # such a check in.
    page = not _carries_its_evidence(raw)
    for check in checks:
        if (
            not isinstance(check, dict)
            or not isinstance(check.get("name"), str)
            or check["name"] not in names
        ):
            continue
        public = {"name": check["name"]}
        for key, permitted in [
            ("status", _STATUSES),
            ("role", _ROLES),
            ("scope", {"retained", "retired", "needs_adaptation"}),
        ]:
            if isinstance(check.get(key), str) and check[key] in permitted:
                public[key] = check[key]
        if "capabilities" in check:
            public["capabilities"] = _id_list(check["capabilities"], known)
        if isinstance(check.get("reason"), str) and _CODE.fullmatch(check["reason"]):
            public["reason"] = check["reason"]
        why = check.get("not_criterion") if page else aside.get(check["name"])
        if public.get("scope") == "retained" and _marked({"status": public.get("status"), "not_criterion": why}):
            public["not_criterion"] = why
        result["checks"].append(public)
    actual = raw.get("actual_size")
    if isinstance(actual, dict):
        public = {
            key: (None if actual[key] is None and ((key == "estimated_source_lines" and plan.get("mode") == "rewrite")
                  or (key == "retained_percent" and plan.get("size_measurement") and plan["baseline"]["total_tokens"] == 0)) else _number(actual[key]))
            for key in [
                "baseline_source_lines",
                "source_lines",
                "source_files",
                "retained_percent",
                "target_percent",
                "target_source_lines",
                "estimated_source_lines",
            ]
            if key in actual
        }
        if plan.get("size_measurement"):
            if actual.get("metric") != "tokens" or actual.get("tokenizer") != plan["baseline"]["tokenizer"]:
                raise ValueError("Verification code-size metric differs from the frozen plan")
            public.update(metric="tokens", tokenizer=dict(actual["tokenizer"]))
            if "measurement_sha256" in actual:
                if not isinstance(actual["measurement_sha256"], str) or not _HASH.fullmatch(actual["measurement_sha256"]):
                    raise ValueError("Invalid candidate code token measurement digest")
                public["measurement_sha256"] = actual["measurement_sha256"]
            public.update({key: _number(actual.get(key), integer=key in {"source_tokens", "configuration_tokens", "total_tokens", "baseline_tokens"})
                           for key in ("source_tokens", "configuration_tokens", "total_tokens", "baseline_tokens", "target_tokens", "source_retained_percent")})
            if (public["source_tokens"] + public["configuration_tokens"] != public["total_tokens"]
                    or public["baseline_tokens"] != plan["baseline"]["total_tokens"]
                    or public["target_tokens"] != math.floor(public["baseline_tokens"] * plan["retain_percent"] / 100)):
                raise ValueError("Verification code token totals or target differ from the plan")
            expected_percent = 100 * public["total_tokens"] / public["baseline_tokens"] if public["baseline_tokens"] else (100 if public["total_tokens"] == 0 else None)
            if ((expected_percent is None and public.get("retained_percent") is not None)
                    or (expected_percent is not None and (public.get("retained_percent") is None or not math.isclose(public["retained_percent"], expected_percent, abs_tol=1e-8)))):
                raise ValueError("Verification retention uses a different token denominator")
        for key in ["complete", "target_met"]:
            if key in actual and type(actual[key]) is bool:
                public[key] = actual[key]
        required = {"source_lines", "source_files", "retained_percent", "estimated_source_lines"}
        if required <= public.keys():
            result["actual_size"] = public
    result["budget_status"] = (
        raw.get("budget_status")
        if isinstance(raw.get("budget_status"), str)
        and raw["budget_status"] in {"met", "unmet", "unverified"}
        else "unverified"
    )
    if raw.get("verification_scope") in {"full", "targeted"}:
        result["verification_scope"] = raw["verification_scope"]
    progress = raw.get("rewrite_progress")
    if isinstance(progress, dict):
        public = {"priority": "functionality_first"}
        for key in ("author_attempts", "repair_attempts", "optimization_attempts", "restorations",
                    "rejected_attempts", "failed_optimizations", "max_optimization_attempts"):
            public[key] = _number(progress.get(key), integer=True)
        if progress.get("stop_reason") not in {None, *STOP_REASONS}:
            raise ValueError("Invalid repair stop reason")
        public["stop_reason"] = progress.get("stop_reason")  # Why repair stopped; None when it did not.
        if type(progress.get("accepted_candidate_available")) is not bool:
            raise ValueError("Invalid accepted candidate availability")
        public["accepted_candidate_available"] = progress["accepted_candidate_available"]
        public["behavior_acceptance"] = progress.get("behavior_acceptance")
        if public["behavior_acceptance"] not in {"passed", "not_established"}:
            raise ValueError("Invalid rewrite behavior acceptance")
        # The record has to bear the acceptance (_accepted), and so has the page it becomes here, by the rule
        # a page is held to: what is published as accepted can be previewed again. A job's own record
        # always makes such a page. One that says of a check what no comparison says (regressed, of a
        # check its list calls flaky on the original) is accepted by the job's rule, which reads the
        # list, and would make a page that states acceptance beside a check that regressed.
        if public["behavior_acceptance"] == "passed" and not (
                _accepted(raw) and _published_accepted(result, _retained(result))):
            raise ValueError("Behavior acceptance requires full passing comparison evidence")
        # A job with performance acceptance on says how the delivered candidate's comparison with the
        # original ended and what it spent on performance repairs. The progress of any other job has
        # none of the three, and its view keeps the fields it always had.
        if "performance_acceptance" in progress:
            from .performance_evidence import ACCEPTANCE
            if progress["performance_acceptance"] not in ACCEPTANCE:
                raise ValueError("Invalid rewrite performance acceptance")
            public["performance_acceptance"] = progress["performance_acceptance"]
        for key in ("performance_repair_attempts", "max_performance_repairs"):
            if key in progress:
                public[key] = _number(progress[key], integer=True)
        public["size_acceptance"] = result["budget_status"]
        result["rewrite_progress"] = public
    if plan.get("size_measurement") and result["budget_status"] == "met":
        size = result.get("actual_size", {})
        if not plan["size_measurement"]["complete"] or not size.get("complete"):
            result["budget_status"] = "unverified"
        elif size["total_tokens"] > size["target_tokens"]:
            raise ValueError("A code token budget cannot pass above its frozen target")
    if "rewrite_progress" in result:
        result["rewrite_progress"]["size_acceptance"] = result["budget_status"]
    if "installation_evidence" in raw:
        install = raw["installation_evidence"]
        allowed = {"status", "checks_passed", "checks_total", "environment_metadata_complete"}
        if (
            not isinstance(install, dict)
            or set(install) != allowed
            or not isinstance(install.get("status"), str)
            or install["status"] not in {"passed", "failed", "not_run", "not_configured"}
            or type(install.get("environment_metadata_complete")) is not bool
        ):
            raise ValueError("Invalid installation evidence in nanolize view")
        passed = _number(install["checks_passed"], integer=True)
        total = _number(install["checks_total"], integer=True)
        if passed > total:
            raise ValueError("Installation passes exceed total checks in nanolize view")
        result["installation_evidence"] = dict(install)
    ledger = raw.get("obligation_ledger")
    if isinstance(ledger, dict) and isinstance(ledger.get("records"), list):
        states = {"verified", "failed", "partial", "unknown", "retired", "carried"}
        def accepted(value, choices):
            return isinstance(value, str) and value in choices
        records = []
        seen = set()
        for item in ledger["records"]:
            if not isinstance(item, dict) or not accepted(item.get("capability"), known) or item["capability"] in seen:
                continue
            seen.add(item["capability"])
            record = {"capability": item["capability"], "status": item.get("status") if accepted(item.get("status"), states) else "unknown", "obligations": []}
            for obligation in item.get("obligations", []) if isinstance(item.get("obligations"), list) else []:
                if not isinstance(obligation, dict):
                    continue
                safe = {"status": obligation.get("status") if accepted(obligation.get("status"), states) else "unknown"}
                if accepted(obligation.get("check"), names):
                    safe["check"] = obligation["check"]
                if accepted(obligation.get("kind"), {"declared_check", "coverage", "installation", "scope", "retained_child", "adapted_scope", "external_contract"}):
                    safe["kind"] = obligation["kind"]
                record["obligations"].append(safe)
            records.append(record)
        for missing in sorted(known - seen):
            records.append({"capability": missing, "status": "unknown",
                            "obligations": [{"kind": "coverage", "status": "unknown"}]})
        summary = {state: sum(item["status"] == state for item in records) for state in states}
        # Kept code (obligations: carried) is no obligation of the rewrite, like what the selection left out.
        retained = len(records) - summary["retired"] - summary["carried"]
        if not summary["carried"]:
            del summary["carried"]  # as the ledger itself: a view without kept code is the view it was
        raw_summary = ledger.get("summary") if isinstance(ledger.get("summary"), dict) else {}
        summary.update(total=len(records), retained=retained,
                       complete=bool(retained) and len(records) == len(known)
                       and summary["verified"] == retained and raw_summary.get("complete") is True)
        result["obligation_ledger"] = {"records": records, "summary": summary,
                                      "limitations": ["Public summaries omit private evidence bindings and raw output."]}
    coverage = raw.get("leaf_coverage")
    if isinstance(coverage, dict):
        why = coverage.get("why_missing") if isinstance(coverage.get("why_missing"), dict) else {}
        ids = lambda key: [item for item in coverage.get(key) or [] if isinstance(item, str) and item in known]
        result["leaf_coverage"] = {
            "status": coverage["status"] if coverage.get("status") in {"ready", "blocked"} else "unknown",
            "strict": coverage.get("strict") is True,
            "valid": ids("valid"), "missing": ids("missing"), "exempted": ids("exempted"),
            "why_missing": {key: [code for code in value if isinstance(code, str) and _CODE.fullmatch(code)][:10]
                            for key, value in why.items() if key in known and isinstance(value, list)}}
    if raw.get("performance") is not None:
        # What a job with performance acceptance measured against the original, as its delivery
        # recorded it: numbers and enums, counts for the capabilities of this plan and, of a job
        # that measures what the project itself declares, the project's claims as its pages show
        # them (performance_evidence.claim_rows). Whatever else the record holds is dropped, and
        # a record that is no such summary publishes nothing, which is what a job without the
        # switch does.
        from .performance_evidence import public_view
        measured = public_view(raw["performance"])
        if measured is not None:
            if "capabilities" in measured:
                measured["capabilities"] = {key: counts for key, counts in measured["capabilities"].items() if key in known}
            result["performance"] = measured
    return result


def render_public_preview(html_path: str | Path, expires_at: str) -> bytes:
    """Return sanitized HTML bytes; the hosting server must enforce the expiry.

    Names, goals, labels, and descriptions are the user's published content.
    All executable assets come from the installed nanolize package, never the input
    HTML. The original manifest hash stays intact for selection-file imports.
    """
    try:
        expiry = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
        if expiry.tzinfo is None or expiry.utcoffset() is None:
            raise ValueError("Timezone is required")
        expiry = expiry.astimezone(timezone.utc)
    except (AttributeError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("expires_at must be an ISO 8601 timestamp with a timezone") from error
    payload = _read_payload(html_path)
    plan = _public_plan(payload["plan"])
    verification = _public_verification(payload.get("verification"), plan)
    public_payload = {"plan": plan, "verification": verification}
    routing = payload.get("execution")
    if isinstance(routing, dict) and routing.get("mode") == "portal":
        public_payload["execution"] = _execution_config(routing)
    expiry_text = expiry.strftime("%Y-%m-%d %H:%M:%S UTC")

    def public(template):
        banner = ('<section class="public-banner" data-nanolize-public="true" aria-label="Temporary public preview">'
                  "<strong>Temporary public preview · Anyone with this link can view this map.</strong>"
                  '<span>Expires <time datetime="' + expiry.isoformat() + '">' + expiry_text + "</time></span></section>")
        template = template.replace("LOCAL · OFFLINE", "TEMPORARY · PUBLIC", 1)
        template = template.replace("</header>", "</header>\n" + banner, 1)
        return template.replace("<body>", '<body data-nanolize-public="true" data-expires-at="' + expiry.isoformat() + '">', 1)
    document = render_page(plan["name"], public_payload, template=public, style=(
        "\n.public-banner{padding:12px 5.5%;background:var(--warn-soft);border-bottom:1px solid var(--warn-line);"
        "color:var(--yellow-12);display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;"
        "font-size:var(--text-3)}.public-banner strong{font-weight:600}.public-banner time{font-weight:600}"))
    return document.encode("utf-8")
