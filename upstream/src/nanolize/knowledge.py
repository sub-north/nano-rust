# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded knowledge of the selected capabilities, for the author: what the capability graph states.

Graph structure is evidence about relationships, not a specification of behavior.
These filters reject recognizable implementation payloads: the package holds prose and
declarations, never code. What the original does in detail an author reads in the
original's files it is lent for a call (source_reference), not here.
"""
from __future__ import annotations

import collections
import contextlib
import contextvars
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import threading
import urllib.parse

from . import prompts
from .records import canonical, digest as _digest, loads_strict, redirected
from .rewrite_policy import author_budget, policy_instructions, rewrite_policy, validate_budget

MAX_BYTES = 16 * 1024 * 1024
MAX_CONTRACTS = 10000
# The fields a record had when it was a fact of a test (which checks and tests it came from). No
# version since writes facts: a record with one of them marks its plan as an earlier version's.
EARLIER_FIELDS = {"tested_by", "cases"}
MAX_RELATIONS = 50000
MAX_EVIDENCE = 50000
MAX_GLOBALS = 128
MAX_GLOBAL_TEXT = 65536
MAX_TEXT = 8000
MAX_QUERY_BYTES = 256 * 1024
KINDS = {"interface", "data", "behavior", "compatibility", "invariant", "example", "acceptance", "unknown"}
STATUSES = {"extracted", "observed", "reviewed", "inferred", "unknown"}
DETAILS = {"inputs", "outputs", "defaults", "preconditions", "postconditions", "errors", "state_changes", "compatibility",
           "type_annotations", "callers", "automatic_behavior", "diagnostics", "performance", "legacy_inputs"}
REQUIREMENT_DIMENSIONS = {
    "typed_interfaces": {"type_annotations"},
    "input_validation": {"inputs", "preconditions", "errors"},
    "automatic_behavior": {"automatic_behavior"},
    "diagnostics": {"diagnostics"},
    "performance": {"performance"},
    "legacy_compatibility": {"legacy_inputs", "callers"},
}
RELATIONS = {"required", "related", "hierarchy", "tested_by"}
EVIDENCE = {"graph", "review", "observation", "documentation"}
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}\Z")
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_HEAD = re.compile(r"[a-f0-9]{40,64}\Z")
# Typographic quotation marks: single and double curly quotes, low and reversed ones, angle quotes, corner
# brackets and the full-width forms. A mark that opens a quotation in one language closes it in another, so
# each of them counts as the ASCII quotes do: a path ends before one (_REST, _PART) and may start after one
# (_BEFORE, _LOCAL). python-dotenv: a fact that quoted the value “C:\Users\” was refused, because the closing
# mark was read as the first character of what lies in the profile directory. Review: a host path right after
# a mark (“/home/alice/notes”) was no location at all, in an author's text and in a public view.
_QUOTES = ("\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f\u00ab\u00bb\u2039\u203a"
           "\u300c\u300d\u300e\u300f\uff02\uff07")
# What public views redact: anything shaped like an absolute path (except portable system locations and HTTP
# routes; ~/ is user-relative), a drive or a share, where one can start: at the beginning or after white space,
# a quote of either kind, ( = ` : [ { or a comma. What is redacted runs on through a typographic mark, so that
# nothing of a path stays behind one. Text is refused by local_location below, which is narrower.
_LOCAL = re.compile(r"""(?<![^\s"'(=`:\[{,""" + _QUOTES + r"""])(?<!(?:GET|PUT) )(?<!(?:POST|HEAD) )(?<!PATCH )(?<!DELETE )(?:/(?!(?:dev|proc|sys|etc|usr|s?bin|lib|tmp|var/tmp)\b)\w|[A-Za-z]:[/\\]|\\\\)[^\s"'`)]*""")
# Top-level directories where hosts keep users', projects' and mounted files, each with something below it.
# Case matters (/users/42 is a route). A name that is as often a route's first word (/app, /project, /projects,
# /builds, /export, /shared, /storage, /content) is not here: such a path is refused by what it names (a home
# directory, a file of source code) or as a directory the run uses, and kept otherwise.
_HOST_DIRS = ("home", "Users", "root", "mnt", "media", "Volumes", r"lustre\d*", r"nfs\d*", r"gpfs\d*", "data", "opt",
              "srv", r"scratch\d*", "pscratch", "afs", "cvmfs", "cluster", "net", "nix", "work", "workspace",
              "workspaces", "private", "Library", "Applications", "System", "cygdrive", "fsx", "dbfs", "kaggle",
              "content/drive", r"run/(?:user|media)", r"var(?!/tmp\b)")
_TEMPORARY_DIRS = ("tmp", "var/tmp")
# The same on every host, so a run under one never makes everything beside it a location: /tmp/out, /usr/bin/env.
_PORTABLE_DIRS = {"dev", "proc", "sys", "etc", "usr", "bin", "sbin", "lib", "lib64", "tmp", "var"}
_REST = r"""[^\s"'`)""" + _QUOTES + "]*"
# A character of one path segment. None of the characters a path may start after (_START), so that the scan of
# one path ends where the next can begin and a long run of them is read once, not once for each.
_PART = r"""[^\s"'`)/\\:=,(\[{""" + _QUOTES + "]"
_BEFORE = r"""\s"'(=`:\[{,""" + _QUOTES
# Where an absolute path starts: at the beginning or after white space, a quote of either kind, ( = ` : [ { or a comma; after
# the slashes of a URL without a host (sqlite:///home/x) and of //home/x; after a one-letter flag (-I/home/x).
# Never a URL's host (http://data/x) and never the route of an HTTP request line. A file: URL is looked at
# apart (_FILE_URL): what stands in one is not judged by these shapes.
_START = ("(?:(?<![^" + _BEFORE + "])|(?<=://)|(?<=[" + _BEFORE.replace(":", "") + "]/)|(?<=^/)"
          "|(?<=[" + _BEFORE + "]-[A-Za-z])|(?<=^-[A-Za-z]))"
          r"(?<!(?:GET|PUT) )(?<!(?:POST|HEAD) )(?<!PATCH )(?<!DELETE )(?<!OPTIONS )(?<!TRACE )(?<!CONNECT )")
# A file of source code or of a Python project's settings; a page, style sheet, script or data file a server
# hands out (.html, .css, .js, .json, .txt) is none.
_SOURCE_FILE = r"\.(?:py[iwxdc]?|pxd|so|c|cc|cpp|cxx|h|hh|hpp|cuh?|java|rs|go|rb|sh|ipynb|cfg|ini|toml)(?![\w.])"
# _EXAMPLE: the placeholder directory of documentation and tests, /path/to/... and C:\path\to\..., names no host
# whatever file it ends in ("/path/to/script.py" is the value three facts of python-dotenv's tests were dropped for).
_POSIX = (
    _START + r"/(?:%s)/+" + _PART + _REST,                                          # under a host directory
    _START + "/(?:" + _PART + "+/+){1,6}?(?:home|homes|Users)/+" + _PART + _REST,   # a home directory, at any depth
    _START + "/(?!path/+to/)(?:" + _PART + "+/+)+" + _PART + "*" + _SOURCE_FILE,    # a file of source code (_EXAMPLE)
    r"(?<![\w/.~-])~[A-Za-z_][\w.-]*/" + _PART + _REST,                             # a named user's home
)
# On a drive (separators may be doubled by escaping): what lies in a profile or system directory, or a file of
# source code; a share \\host\name (escaped: \\\\host\\name) and the long-path prefix \\?\. An escaped newline (\\n),
# an example such as "C:\path\to\wheel.whl" and the bare directory, which every such host has ("C:\Users", as
# "/home" is none: a test's parameter in python-dotenv), are none of these.
_WINDOWS = (
    r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]+(?i:Users|Documents and Settings|Program Files(?: \(x86\))?|ProgramData|Windows)[\\/]+"
    + _PART + _REST,
    r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]+(?!path[\\/]+to[\\/])(?:" + _PART + r"+[\\/]+)*" + _PART + "*" + _SOURCE_FILE,
    r"(?<![\w\\])(?:\\\\(?!\\)[\w.$-]+\\(?!\\)|\\\\\\\\(?!\\)[\w.$-]+\\\\(?!\\))[\w.$-]" + _REST,
    r"(?<![\w\\])(?:\\\\|\\\\\\\\)\?\\" + _REST,
)
# A file: URL with the path it names: file:///home/x, file://host/home/x, file:/home/x and file:///C:/Users/x.
# Its path is a value of the product as often as a place on a host (PEP 610's own example of a direct URL is
# file:///home/user/project; packaging: a fact that stated it was dropped), so it is no location by its shape:
# only one that points into a directory this run uses is refused (local_location). The URL ends where another
# path can begin (_PART; after its drive, if it names one), and escaped line breaks or tabs right behind it
# end it like a blank: what is glued to it in a list, a link or the next line of a recorded value
# (file:///wheels,/home/x, [file:///a](/home/x), file:///a\n/home/x, file:///a\r\n/home/x) is text like any
# other. The scheme stands by itself or behind a plus (git+file:): --log-file:/home/x and key-file:/srv/x are
# an option and a key with a path.
_FILE_URL = re.compile(r"(?i)(?<![\w-])file:(?://[\w.-]*)?/(?:/?[A-Za-z]:)?(?:" + _PART + r"|/)*(?:\\+[nrt])*")
# The directories text is being written in (written_in): refused by local_location like the roots it is given.
_WRITTEN = contextvars.ContextVar("nanolize_written_in", default=())
_CODE = re.compile(r"```|(?m:^\s*(?:async\s+def\s|def\s+\w+\s*\(|class\s+\w+(?:\s*[:({])|import\s+\w|from\s+\S+\s+import\s|#\s*include\s|function\s+\w*\s*\(|return\s+\S|for\s+\w+\s+in\s|while\s+.+:|if\s+.+:))|\b(?:eval|exec|compile)\s*\(|=>\s*\{|\b(?:ast\.\w+|FunctionDef|ClassDef|ast_type)\b")
LIMITATIONS = [
    "This package contains selected semantic requirements, not original implementation, tests or history.",
    "Static relationships between capabilities cannot establish complete behavior or semantic equivalence.",
    "Unknown requirements remain explicit; a smaller source target never authorizes dropping selected behavior.",
    "Content filters reject obvious implementation text, but do not prove source isolation or prevent prose from reproducing an implementation.",
    "Use a fresh implementer context and a separately restricted workspace; the original's frozen tests belong to the verifier, and its source is read only from the files a job lends for a call.",
    "Package digests detect changes relative to a trusted receipt; they are not signatures or evidence of correctness.",
]
# The second sentence as every package of an earlier version holds it, whether or not a graph was imported for
# its plan: such a package is refused as an earlier version's, not as an altered one (_package).
EARLIER_LIMITATION = "Static Graphify relationships cannot establish complete behavior or semantic equivalence."
_FILES = ("overview.md", "capabilities.json", "contracts.jsonl", "relations.jsonl", "evidence.jsonl")


def _json(value):
    try:
        return canonical(value)
    except (ValueError, TypeError, RecursionError) as error:
        raise ValueError("Knowledge must be finite, bounded JSON") from error


def _bounded(value):
    text = _json(value)
    if len(text.encode()) > MAX_BYTES:
        raise ValueError("Knowledge exceeds the size limit")


def _object(value, allowed, name, required=None):
    if not isinstance(value, dict) or set(value) - set(allowed) or not set(required or ()) <= set(value):
        raise ValueError("Invalid " + name + " fields")
    return value


def _list(value, limit, name):
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError("Invalid bounded " + name)
    return value


def _id(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Invalid knowledge identifier")
    return value


@functools.lru_cache(maxsize=64)
def _locations(names):
    """The pattern of a location of a host: what _POSIX and _WINDOWS describe, with ``names`` as the
    host directories."""
    return re.compile("|".join([_POSIX[0] % "|".join(names), *_POSIX[1:], *_WINDOWS]))


@functools.lru_cache(maxsize=64)
def _directories(exact):
    """The pattern of one of the directories ``exact`` wherever it stands, with what follows it."""
    return re.compile("|".join("(?:" + re.escape(root) + r")(?![\w-])" + _REST for root in exact))


@functools.lru_cache(maxsize=8)
def _resolved(directory):
    return os.path.realpath(directory)


def _spellings(directory):
    """An absolute directory as given and as resolved, without a trailing separator."""
    directory = str(directory)
    if not os.path.isabs(directory) and not re.match(r"[A-Za-z]:[\\/]", directory):
        return set()  # "." of a portable plan: no directory of this host
    return {found for found in (directory.rstrip("/\\"), _resolved(directory).rstrip("/\\")) if found}


@contextlib.contextmanager
def written_in(*directories):
    """While text written on this host is checked (a manifest being planned, knowledge compiled for
    an author): the directories it was written in, which local_location then refuses wherever they
    stand. Checking frozen text again (a replan, a bundle verified elsewhere) names none, so the
    same text is judged the same there."""
    token = _WRITTEN.set((*_WRITTEN.get(), *(str(directory) for directory in directories)))
    try:
        yield
    finally:
        _WRITTEN.reset(token)


def local_location(text, roots=(), temporary=False):
    """The first location of a host or of this run that ``text`` names, else None.

    Of this run: the home directory, the working directory, the directories named by written_in and
    the caller's ``roots``, each refused wherever it stands in the text (after a flag, in a URL,
    in a request line). ``roots`` are where a model wrote the text (a test designer's
    workspace): there everything under their top-level directory is a location too,
    unless that is a portable system directory. The other directories never widen, so text that
    was accepted where it was written is not refused where it is checked again: by a job under
    another directory, or on the host that verifies a bundle. A directory right under the root
    counts only when it is named (written_in("/app"): every path below /app, where a path can
    start; the bare '/app' stays a value); as a home or working directory it is no text to refuse.

    Of a host, by what the path names (_POSIX, _WINDOWS): a directory where hosts keep users',
    projects' and mounted files, a home directory at any depth, a file of source code, a Windows
    profile or system directory, a share; with ``temporary`` (for what leaves this host) also a
    temporary directory. Not inside a file: URL (_FILE_URL): the path of one is a value of the
    product as often as a place (a direct URL such as file:///home/user/project in a test of
    packaging metadata), so such a URL is refused only where it points into a directory of
    this run, which is refused wherever it stands, in the URL's own spelling too (percent-
    encoded: file:///opt/a%20b/tree/x for "/opt/a b/tree"). What is glued to the URL where a
    path can begin is no part of it and is judged like any other text.

    Everything else that looks absolute is a product value and kept: a URL path or route ("/app",
    "/redirect/1", "/app/static/site.css"), a file: URL that does not point into a directory of
    this run, an http: URL, an example
    ("/path/to/file", "C:\\path\\file.whl"), an escaped newline, and the portable system
    locations /dev/null, /etc/hosts, /tmp/out and ~/.cache. Residual risk: a host path that
    names no source file or home directory, under a top-level directory that is neither listed
    nor the one a model's workspace is under (/project/alice/notes); a temporary path under
    no directory the caller named; and a file: URL into a directory of a host that this run
    does not use (file:///home/alice/x.txt), one under the top-level directory of a model's
    workspace among them.
    """
    names, exact = [*_HOST_DIRS, *(_TEMPORARY_DIRS if temporary else ())], []

    def used(directory, widen=False):
        for directory in _spellings(directory):
            parts = Path(directory).parts
            if len(parts) > 2:
                exact.append(directory)
            # A top-level directory (/app) is everything under it, which is how its neighbours count too.
            if directory.startswith("/") and len(parts) > 1 and parts[1] not in _PORTABLE_DIRS and (
                    widen or len(parts) == 2):
                names.append(re.escape(parts[1]))

    for root in roots:
        used(root, widen=True)
    for directory in _WRITTEN.get():
        used(directory)
    for known in (Path.home, os.getcwd):
        try:
            for directory in _spellings(known()):
                if len(Path(directory).parts) > 2:  # a home of /root or a working directory of /app is no text to refuse
                    exact.append(directory)
        except (OSError, RuntimeError, KeyError):  # no home, or a working directory that is gone
            pass
    # A file URL's host is no part of its path: file://localhost/home/x names /home/x.
    text = re.sub(r"(?i)\bfile://[\w.-]+/", "file:///", text)
    exact = tuple(dict.fromkeys(exact))
    # A directory of this run, wherever it stands; and what a path names, but not inside a file: URL,
    # which is blanked out for that reading (the text keeps its length, so the first of the two is the first).
    found = [_directories(exact).search(text) if exact else None,
             _locations(tuple(dict.fromkeys(names))).search(
                 _FILE_URL.sub(lambda url: "file:" + " " * (len(url.group(0)) - 5), text))]
    found = [(match.start(), match.group(0)) for match in found if match]
    # A URL spells a directory with percent-encoding where it has to (file:///opt/a%20b/tree/x for
    # "/opt/a b/tree"): its path is compared with the directories of this run decoded as well.
    for url in _FILE_URL.finditer(text) if exact else ():
        inside = _directories(exact).search(urllib.parse.unquote(url.group(0)))
        if inside:
            found.append((url.start(), inside.group(0)))
    return min(found, key=lambda item: item[0])[1] if found else None


def _text(value, name="knowledge text", limit=MAX_TEXT, roots=()):
    """``value`` when it is bounded text an author may read: no location of a host or of this run
    (local_location; ``roots`` are the directories the caller knows this run uses), no code, no trace."""
    if not isinstance(value, str) or len(value) > limit or any(ord(c) < 32 and c not in "\n\t" for c in value):
        raise ValueError("Invalid bounded " + name)
    if local_location(value, roots):
        raise ValueError(name + " contains an absolute location")
    if _CODE.search(value) or re.search(r"\b[A-Za-z0-9+/]{200,}={0,2}\b", value):
        raise ValueError(name + " contains implementation-like content")
    # Reject common copied traceback/code fences, including single-line bodies.
    if "Traceback (most recent call last)" in value or re.search(r"\b(?:def\s+\w+\([^\n]*\)\s*:|function\s*\([^\n]*\)\s*\{)", value):
        raise ValueError(name + " contains implementation-like content")
    return value


def _refs(value, known, name):
    items = _list(value, 500, name)
    if any(not isinstance(x, str) or x not in known for x in items) or len(set(items)) != len(items):
        raise ValueError("Unknown or duplicate " + name)
    return sorted(items)


def _binding(understanding):
    if understanding is None:
        return {}
    if not isinstance(understanding, dict) or not isinstance(understanding.get("source"), dict):
        raise ValueError("Invalid knowledge source binding")
    source = understanding["source"]
    result = {"graph_sha256": understanding.get("graph_sha256"),
              "content_sha256": source.get("content_sha256"), "git_head": source.get("git_head")}
    return _validate_binding(result)


def _validate_binding(value):
    _object(value, {"graph_sha256", "content_sha256", "git_head"}, "source binding")
    if not value:
        return {}
    if set(value) != {"graph_sha256", "content_sha256", "git_head"}:
        raise ValueError("Knowledge source binding must be complete")
    for key, pattern in (("graph_sha256", _HASH), ("content_sha256", _HASH), ("git_head", _HEAD)):
        if not isinstance(value[key], str) or not pattern.fullmatch(value[key]):
            raise ValueError("Invalid knowledge source digest")
    return dict(value)


def normalize_knowledge(value, capability_ids, understanding=None):
    """Validate declarative knowledge without reading or executing project files."""
    _bounded(value)
    known = set(capability_ids)
    if not known or len(known) > 500 or any(_id(x) != x for x in known):
        raise ValueError("Invalid capability identifiers for knowledge")
    fields = {"schema_version", "overview", "source_binding", "capabilities_sha256", "contracts", "relations", "evidence"}
    _object(value, fields, "knowledge", fields)
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("Unsupported knowledge schema_version")
    semantic_digest = value["capabilities_sha256"]
    if not isinstance(semantic_digest, str) or not _HASH.fullmatch(semantic_digest):
        raise ValueError("Invalid capability semantics digest")
    binding = _validate_binding(value["source_binding"])
    if binding != _binding(understanding):
        raise ValueError("Knowledge source binding differs from understanding")
    evidence, evidence_ids = [], set()
    for item in _list(value["evidence"], MAX_EVIDENCE, "evidence"):
        _object(item, {"id", "kind", "description"}, "evidence", {"id", "kind", "description"})
        key = _id(item["id"])
        if key in evidence_ids or not isinstance(item["kind"], str) or item["kind"] not in EVIDENCE:
            raise ValueError("Duplicate evidence or invalid evidence kind")
        evidence_ids.add(key)
        description = _text(item["description"], "evidence " + key + " description")
        if re.search(r"(?:\b[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:py|cpp|cu|h|c|js|ts|rs|go)\b|\b(?:file|symbol|function|class):[^\s]+", description):
            raise ValueError("Evidence descriptions cannot contain source paths or raw symbol identifiers")
        evidence.append({"id": key, "kind": item["kind"], "description": description})
    contracts, contract_ids, globals_text = [], set(), 0
    for item in _list(value["contracts"], MAX_CONTRACTS, "contracts"):
        fields = {"id", "capabilities", "kind", "statement", "status", "evidence_ids", "details"}
        if isinstance(item, dict) and EARLIER_FIELDS & set(item):
            raise ValueError(_earlier("the knowledge holds test facts"))
        _object(item, fields, "contract", fields - {"details"})
        key = _id(item["id"])
        if key in contract_ids:
            raise ValueError("Duplicate contract identifier")
        contract_ids.add(key)
        if not isinstance(item["kind"], str) or item["kind"] not in KINDS or not isinstance(item["status"], str) or item["status"] not in STATUSES:
            raise ValueError("Invalid contract kind or status")
        if item["kind"] == "unknown" and item["status"] != "unknown":
            raise ValueError("Unknown contracts must have unknown status")
        refs = _refs(item["capabilities"], known, "contract capabilities")
        statement = _text(item["statement"], "contract " + key + " statement")
        if not statement.strip():
            raise ValueError("Contract statement cannot be empty")
        details = _object(item.get("details", {}), DETAILS, "contract details")
        clean_details = {k: [_text(s, f"contract {key} details.{k}[{index}]", 2000)
                             for index, s in enumerate(_list(v, 32, "contract details"))]
                         for k, v in sorted(details.items())}
        eids = _refs(item["evidence_ids"], evidence_ids, "contract evidence")
        if item["status"] in {"observed", "extracted"} and not eids:
            raise ValueError("Observed/extracted contracts need provenance evidence")
        normalized = {"id": key, "capabilities": refs, "kind": item["kind"], "statement": statement,
                      "status": item["status"], "evidence_ids": eids, "details": clean_details}
        if len(_json(normalized).encode()) > 16384:
            raise ValueError("Contract exceeds the per-record context budget")
        if not refs:
            globals_text += len(_json(normalized).encode())
        contracts.append(normalized)
    if sum(not c["capabilities"] for c in contracts) > MAX_GLOBALS or globals_text > MAX_GLOBAL_TEXT:
        raise ValueError("Global requirements exceed the always-included context budget")
    relations, relation_ids = [], set()
    for item in _list(value["relations"], MAX_RELATIONS, "relations"):
        fields = {"id", "source", "target", "kind", "status", "evidence_ids"}
        _object(item, fields, "relation", fields)
        key = _id(item["id"])
        if key in relation_ids:
            raise ValueError("Duplicate relation identifier")
        relation_ids.add(key)
        if (not isinstance(item["source"], str) or not isinstance(item["target"], str)
                or item["source"] not in known or item["target"] not in known or item["source"] == item["target"]):
            raise ValueError("Unknown or identical relation endpoints")
        if not isinstance(item["kind"], str) or item["kind"] not in RELATIONS or not isinstance(item["status"], str) or item["status"] not in STATUSES:
            raise ValueError("Invalid relation kind or status")
        if item["kind"] == "required" and item["status"] != "reviewed":
            raise ValueError("Required knowledge relationships need explicit review")
        relations.append({"id": key, "source": item["source"], "target": item["target"],
                          "kind": item["kind"], "status": item["status"],
                          "evidence_ids": _refs(item["evidence_ids"], evidence_ids, "relation evidence")})
    result = {"schema_version": 1, "overview": _text(value["overview"], "overview", 8000),
              "source_binding": binding, "capabilities_sha256": semantic_digest,
              "contracts": sorted(contracts, key=lambda x: x["id"]),
              "relations": sorted(relations, key=lambda x: x["id"]), "evidence": sorted(evidence, key=lambda x: x["id"])}
    _bounded(result)
    return result


def _opaque(prefix, *parts):
    return prefix + "-" + _digest(parts)[:24]



def _capability_digest(manifest):
    nodes = []
    for n in manifest["capabilities"]:
        nodes.append({"id": n["id"], "label": n.get("label", n["id"]), "description": n.get("description", ""),
                      "parent": n.get("parent"), "required": n.get("required", False),
                      "depends_on": sorted(n.get("depends_on", [])),
                      "features": [{"id": f.get("id"), "label": f["label"], "description": f.get("description", "")}
                                   for f in n.get("features", [])],
                      # A graph-contract manifest's external contract is part of what its knowledge states.
                      **({"surface": n["surface"], "interface": list(n.get("interface", []))} if "surface" in n else {})})
    return _digest({"name": manifest.get("name", ""), "goal": manifest.get("goal", ""),
                    "capabilities": sorted(nodes, key=lambda n: n["id"])})


def validate_knowledge_manifest(manifest):
    """Reject a library bound to different human-facing capability semantics."""
    if not isinstance(manifest, dict) or "knowledge" not in manifest:
        raise ValueError("Manifest has no attached knowledge library")
    library = normalize_knowledge(manifest["knowledge"], [n["id"] for n in manifest["capabilities"]], manifest.get("understanding"))
    if library["capabilities_sha256"] != _capability_digest(manifest):
        raise ValueError("Knowledge capability semantics are stale. Remove the old knowledge field, review independent enrichment, and rebuild the library explicitly.")
    return library


def _earlier(found):
    return ("This was written by an earlier version of nanolize: " + found + ". This version writes no test "
            "facts and lends the original's source to every author call, and it reads no plan, job, bundle or "
            "report of the earlier kind. Use the version that wrote it, or start a new run with this one.")


def earlier_version(plan=None, config=None, policy=None, evidence=None):
    """Why a saved record is an earlier version's and not this one's to read, as the message for
    whoever asked, or None when nothing marks it.

    What marks one: a ``plan`` (a capability plan, or anything with its ``manifest``) whose knowledge
    holds a fact of a test (a record with ``tested_by`` or ``cases``; an id that starts with
    ``fact.`` marks nothing, an owner's library may name a record so); a job's ``config`` with the
    ``source_reference`` setting, or whose leaf test policy (``check_validation``) has the ``facts``
    switch; a frozen validity ``policy`` with that switch; a comparison's ``evidence`` of its
    author's workspace (``rewrite_evidence``) that still says whether original source was copied
    there (``original_source_copied_to_authoring``: this version's record says that source is
    lent). Such a job was frozen with a step this version does not have and lent source by a rule
    it does not have, so its evidence is not re-read here: no field is translated, the record is
    refused with the message. A plan whose manifest holds the block of a Graphify import
    (understanding.earlier_block) is an earlier version's too, with that block's own message.
    Input that is no such record at all marks nothing: whoever reads it says what is wrong with it."""
    from .understanding import earlier_block

    manifest = plan.get("manifest") if isinstance(plan, dict) and isinstance(plan.get("manifest"), dict) else plan
    if isinstance(manifest, dict):
        block = earlier_block(manifest.get("understanding"))
        if block:
            return block
        library = manifest.get("knowledge")
        records = library.get("contracts") if isinstance(library, dict) else None
        if any(isinstance(item, dict) and EARLIER_FIELDS & set(item) for item in (records if isinstance(records, list) else [])):
            return _earlier("the knowledge holds test facts")
    if isinstance(config, dict):
        if "source_reference" in config:
            return _earlier("the job has the source_reference setting")
        policy = config.get("check_validation") if policy is None else policy
    if isinstance(policy, dict) and "facts" in policy:
        return _earlier("the leaf test policy has the facts switch")
    if isinstance(evidence, dict) and "original_source_copied_to_authoring" in evidence:
        return _earlier("its author's workspace was recorded as one without original source")
    return None


def graph_library(manifest):
    """The knowledge of a normalized graph-contract manifest (graph_contract): what its graph states,
    derived when the manifest has no library. A library it has holds exactly those records; one
    with anything else is refused, so no detailed library of the original's files and names
    reaches an author through it."""
    derived = build_knowledge({key: value for key, value in manifest.items() if key != "knowledge"})
    if "knowledge" not in manifest:
        return derived
    library = manifest["knowledge"]
    if any(library[key] != derived[key] for key in ("contracts", "overview", "relations", "evidence")):
        raise ValueError("A graph-contract manifest's knowledge holds what its graph states, nothing else. "
                         "Remove the knowledge field: it is derived from the graph "
                         "(nanolize contract-propose writes such a manifest).")
    return library


def build_knowledge(manifest, enrichment=None):
    """Derive honest summaries and unknowns, never invented interface contracts.

    ``manifest`` is a normalized capability manifest; its prose is still
    filtered here for implementation-like content and absolute locations.
    For a graph-contract manifest each interface entry is an interface record and no capability
    gets an "unknown" record: what the external contract does not state is the author's to decide.
    Such a manifest takes no ``enrichment``: its knowledge holds what its graph states, and planning
    refuses a library with anything else (graph_library).

    A record that a capability requires another comes from the manifest's ``depends_on`` alone. What
    the block of a bound manifest (``understanding``) adds is one "related" record for each ordered
    pair of capabilities with references that the structure index resolved through an import, with
    how many of each kind: what the original's code does, never a requirement.
    """
    from .graph_contract import enabled as graph_contract

    graph = graph_contract(manifest)
    if graph and enrichment is not None:
        raise ValueError("A graph-contract manifest takes no enrichment: its knowledge is what its graph states, "
                         "and planning refuses a library with anything else. State what an author needs in the "
                         "capabilities' descriptions, features and interface entries, and build without an "
                         "enrichment.")
    nodes = manifest["capabilities"]
    ids = [n["id"] for n in nodes]
    for node in nodes:  # a refusal names the capability and the field, never the text
        where = "capability " + str(node["id"]) + " "
        _text(node.get("label", node["id"]), where + "label")
        _text(node.get("description", ""), where + "description")
        for index, feature in enumerate(node.get("features", [])):
            _text(feature["label"], f"{where}features[{index}].label")
            _text(feature.get("description", ""), f"{where}features[{index}].description")
    understanding = manifest.get("understanding")
    existing = manifest.get("knowledge")
    if existing is not None:
        library = validate_knowledge_manifest(manifest)
    else:
        library = {"schema_version": 1, "overview": _text(manifest.get("goal", "Implement the selected semantic requirements."), "overview", 8000),
                   "source_binding": _binding(understanding), "capabilities_sha256": _capability_digest(manifest),
                   "contracts": [], "relations": [], "evidence": []}
        review_id = _opaque("e", "manifest-semantic-review")
        library["evidence"].append({"id": review_id, "kind": "review", "description": "Host-authored capability summaries; no behavior execution is implied."})
        status = "reviewed"  # the manifest is its host's; a block is bound to a reviewed manifest only
        for node in nodes:
            cap = node["id"]
            statements = [node.get("description") or node.get("label", cap)]
            statements.extend(f.get("description") or f.get("label", "") for f in node.get("features", []))
            for index, statement in enumerate(statements):
                library["contracts"].append({"id": _opaque("c", cap, index), "capabilities": [cap],
                    "kind": "behavior", "statement": _text(statement), "status": status, "evidence_ids": [review_id], "details": {}})
            for entry in node.get("interface", []) if graph else ():
                library["contracts"].append({"id": _opaque("i", cap, entry), "capabilities": [cap], "kind": "interface",
                    "statement": _text(entry), "status": status, "evidence_ids": [review_id], "details": {}})
            if not graph:
                library["contracts"].append({"id": _opaque("u", cap), "capabilities": [cap], "kind": "unknown", "status": "unknown",
                    "statement": prompts.text("shared.knowledge.statement.unestablished"),
                    "evidence_ids": [], "details": {}})
        for node in nodes:
            for target in node.get("depends_on", []):
                library["relations"].append({"id": _opaque("r", node["id"], target, "required"), "source": node["id"], "target": target,
                    "kind": "required", "status": "reviewed", "evidence_ids": [review_id]})
        for edge in (understanding or {}).get("relations", []):
            if edge.get("kind") != "related":
                continue  # a block holds no other kind; what is required, the manifest's depends_on said above
            eid = _opaque("e", edge["source"], edge["target"], "related", "extracted")
            # In one order whatever the order of the block's keys (a manifest read back from a file has them sorted).
            counted = ", ".join(f"{kind} {number}" for kind, number in sorted((edge.get("counts") or {}).items()))
            library["evidence"].append({"id": eid, "kind": "graph", "description": prompts.render(
                "shared.knowledge.statement.related_references", counted=": " + counted if counted else "")})
            library["relations"].append({"id": _opaque("r", edge["source"], edge["target"], "related"), "source": edge["source"], "target": edge["target"],
                "kind": "related", "status": "extracted", "evidence_ids": [eid]})
    if enrichment is not None:
        _bounded(enrichment)
        _object(enrichment, {"schema_version", "overview", "source_binding", "contracts", "relations", "evidence"}, "knowledge enrichment", {"schema_version"})
        if type(enrichment["schema_version"]) is not int or enrichment["schema_version"] != 1:
            raise ValueError("Unsupported enrichment schema_version")
        if "source_binding" in enrichment and enrichment["source_binding"] != library["source_binding"]:
            raise ValueError("Enrichment source binding differs from the selected graph")
        library = json.loads(_json(library))
        if "overview" in enrichment:
            library["overview"] = enrichment["overview"]
        for field in ("contracts", "relations", "evidence"):
            library[field].extend(_list(enrichment.get(field, []), {"contracts": MAX_CONTRACTS, "relations": MAX_RELATIONS, "evidence": MAX_EVIDENCE}[field], field))
    return normalize_knowledge(library, ids, understanding)


def _validated_plan(plan):
    from .capabilities import replan
    _bounded(plan)
    if not isinstance(plan, dict) or type(plan.get("schema_version")) is not int or plan.get("schema_version") != 1 or plan.get("operation") != "capability_plan":
        raise ValueError("Knowledge compilation needs a frozen capability plan")
    clean = {k: v for k, v in plan.items()
             if k not in {"html_path", "plan_path", "operation_contract_digest", "notice", "scope_check"}}
    try:
        expected = replan(clean)
    except (KeyError, TypeError) as error:
        raise ValueError("Malformed frozen capability plan") from error
    if expected != clean:
        raise ValueError("Frozen capability plan differs from its recomputed inventory, scope or manifest")
    return expected


_FORMATS = {".py": "Python module", ".pyi": "Python stub", ".json": "JSON", ".yaml": "YAML", ".yml": "YAML",
            ".toml": "TOML", ".cfg": "INI", ".ini": "INI", ".txt": "text", ".csv": "CSV", ".md": "Markdown",
            ".rst": "reStructuredText", ".xml": "XML", ".html": "HTML", ".c": "C source", ".h": "C header",
            ".cpp": "C++ source", ".cu": "CUDA source", ".so": "shared library", ".pkl": "pickle", ".pth": "PyTorch file",
            ".npy": "NumPy array", ".npz": "NumPy archive", ".png": "PNG image", ".jpg": "JPEG image", ".svg": "SVG image"}


def carried_contracts(contracts, carried, known=()):
    """``contracts`` as an author of a job that carries the files ``carried`` needs them.

    A carried file is in every candidate unchanged: no author writes it, so what an author needs
    of it is its interface. Records that are about one carried file alone are reduced to that: a
    declaration inventory (an interface record: names and signatures) stays, every other record
    (field by field data, behavior notes) is left out, and one record per such file says where it
    is and what format it has. A record is about a file when it names its path, or names it as a
    resource by a trailing part of the path that no other file of the original ends with
    (``known``: the original's paths); a record that names a file that is not carried stays whole.

    The records about one file are reduced by the capabilities they belong to, one record for each
    list: merged, a record of a capability that a selection keeps and one of a capability it leaves
    out would make a requirement that spans both, which no record stated."""
    carried = [path for path in carried if isinstance(path, str)]
    if not carried:
        return list(contracts)
    kept_paths = set(carried)
    others = [path for path in known if path not in kept_paths]
    patterns = {}

    def ends(path):
        """``path`` and every trailing part of it that starts at a directory boundary."""
        parts = path.split("/")
        return ["/".join(parts[start:]) for start in range(len(parts))]

    # Which trailing parts the other files of the original end with, and how many carried files end with
    # each: read once. Before, every trailing part of every carried path was held against every other path
    # and every carried one (and the set of carried paths was built anew for each path of the original):
    # nineteen seconds for a job that keeps ten thousand files.
    other_ends = {end for other in others for end in ends(other)}
    carried_ends = collections.Counter(end for path in carried for end in ends(path))

    def named(text, path):
        # Every record is asked about every spelling of every carried file and, once it names one, about
        # every other file of the original. The pattern of a spelling can match only where the spelling
        # stands, so a text without it is not searched; and a pattern is compiled once for the call.
        # Built for each question, the patterns of more than 512 spellings pushed one another out of the
        # cache re keeps (its last 512), and every question compiled one: most of a compilation's time
        # for a project that carries hundreds of files.
        if path not in text:
            return False
        pattern = patterns.get(path)
        if pattern is None:
            pattern = patterns[path] = re.compile(r"(?<![\w./-])" + re.escape(path) + r"(?![\w/-])")
        return pattern.search(text) is not None

    def filename(text):
        # What reads as a file's name in a sentence: more than one path segment, or a name with an
        # extension that starts with a letter. A bare word ("labels") is a word of any sentence,
        # and so is a version ("v1.0").
        return "/" in text or re.search(r"[^.]\.[A-Za-z][A-Za-z0-9_]*$", text) is not None

    def tails(path):
        return [tail for tail in ends(path)[1:]
                if filename(tail) and tail not in other_ends and carried_ends[tail] == 1]

    # A file whose own path does not read as a file name (a root file named "labels") is told
    # apart from no sentence: its records stay whole.
    names = {path: [spelling for spelling in (path, *tails(path)) if filename(spelling)] for path in carried}
    kept, dropped = [], {}
    for item in contracts:
        text = item["statement"] + " " + " ".join(value for values in (item.get("details") or {}).values()
                                                   for value in values if isinstance(value, str))
        about = [path for path, spellings in names.items() if any(named(text, spelling) for spelling in spellings)]
        elsewhere = any(named(text, other) for other in others) if about else False
        if len(about) != 1 or elsewhere or item["kind"] == "interface":
            kept.append(item)
        else:
            dropped.setdefault((about[0], tuple(sorted(set(item["capabilities"])))), []).append(item)
    for (path, capabilities), items in sorted(dropped.items()):
        suffix = "." + path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
        kept.append({"id": _opaque("c", "carried", path, *capabilities), "kind": "data", "status": "reviewed",
                     "evidence_ids": [], "details": {}, "capabilities": list(capabilities),
                     "statement": prompts.render(
                         "shared.knowledge.statement.carried_file", path=path, format=_FORMATS.get(suffix, "data file"),
                         records=str(len(items)) + " record" + ("" if len(items) == 1 else "s"),
                         verb="is" if len(items) == 1 else "are")})
    return kept


# What this process has compiled (compile_knowledge): each package as its canonical JSON, under the digest
# of what its compilation read (_compilation), the _KEPT most recently asked for. A job asks for the package
# of its contract in force over and over and, after a change of contract, for that of its requirements
# beside it; a package may be megabytes. Only packages are kept, and only here, in this process's memory,
# where no author writes. A contract is built again from the plan that is passed (rewrite.contract): its
# file keeps the order of that plan's keys, which the digest does not tell.
_KEPT = 4
_COMPILED = collections.OrderedDict()
_COMPILED_LOCK = threading.Lock()


def _compilation(plan):
    """The digest of everything a compilation of ``plan`` reads: the key under which this process
    keeps the package (compile_knowledge).

    The plan, as canonical JSON. A package is a function of what the plan holds, not of the order of
    its keys: the plan is recomputed and compared first, the records are put in order by their ids,
    and the package is returned in canonical form. So the plan a job read from plan.json and the one
    a caller holds with its keys in another order are one plan. Every other difference is another
    key: a plan that an authorization or a diagnostic contract changed in the same job, the same
    scope in another job (its ``root``).

    The rewrite policy, in both wordings, and the statements a compilation itself writes into a
    package (a carried file's record, a requirement of mixed scope, a prerequisite outside the scope):
    the text of the prompt catalog that a package holds. The catalog is read again when its file changes.

    The directories of this run that local_location refuses in text an author reads, as it finds
    them now: those a caller named (written_in) and the one the plan was made in, the home and the
    working directory, each as given and as resolved. They decide whether a compilation is refused,
    never what it returns; with them in the key, a plan that is refused where it is compiled now is
    not handed the package that was compiled for it elsewhere.

    The code (the limitations, the formats of a record) is the same for as long as a process lives.
    Raises ValueError for what cannot be told apart this way (a plan that is no JSON, a catalog that
    cannot be read): compile_knowledge compiles that, and refuses it, as it always did."""
    plan_sha256 = hashlib.sha256(_json(plan).encode()).hexdigest()
    root = plan.get("root") if isinstance(plan, dict) else None
    directories = [sorted(_spellings(directory))
                   for directory in (*_WRITTEN.get(), *([root] if isinstance(root, str) else []))]
    for known in (Path.home, os.getcwd):
        try:
            directories.append(sorted(_spellings(known())))
        except (OSError, RuntimeError, KeyError):  # as local_location finds them: no home, or a working directory that is gone
            directories.append(None)
    return _digest({"plan_sha256": plan_sha256, "directories": directories,
                    "rewrite_policy": [rewrite_policy(graph=graph) for graph in (False, True)],
                    "statements": [
                        prompts.render("shared.knowledge.statement.carried_file", path="", format="", records="", verb=""),
                        prompts.text("shared.knowledge.statement.mixed_scope"),
                        prompts.text("shared.knowledge.statement.excluded_prerequisite")]})


def compile_knowledge(plan):
    """Compile the knowledge of the selected scope; mixed requirements stay unresolved. What an author
    is about to read may not name the directory the plan was made in (written_in).

    A process compiles a plan once. Making one author's workspace asked for the package of the same
    plan four times (rewrite.make_workspace and contract.install_controls, each for the contract and
    for the knowledge), every author call in a workspace twice more, and the compilation of a large
    plan takes many seconds: the 15 workspaces of one parallel group were made in 95 minutes. The
    package is kept under the digest of what its compilation read (_compilation), so a plan that
    changed, a policy that was edited and a run in other directories are compiled again. Each caller
    gets a package of its own, as before: what one caller changes in it, no other caller reads."""
    try:
        key = _compilation(plan)
    except prompts.PromptCatalogError:
        raise  # no plan that cannot be digested: the catalog cannot be used, which stops the step that asks
    except ValueError:
        key = None
    with _COMPILED_LOCK:
        kept = _COMPILED.get(key)
        if kept is not None:
            _COMPILED.move_to_end(key)
    if kept is not None:
        return json.loads(kept)
    package = _compile(plan)
    if key is not None:
        with _COMPILED_LOCK:
            _COMPILED[key] = _json(package)
            _COMPILED.move_to_end(key)
            while len(_COMPILED) > _KEPT:
                _COMPILED.popitem(last=False)
    return package


def _compile(plan):
    """compile_knowledge for a plan this process does not keep the package of."""
    plan = _validated_plan(plan)
    with written_in(plan["root"]):
        library = build_knowledge(plan["manifest"])
    kept = set(plan["selection"]["kept"])
    contracts, relations, blocked = [], [], []
    measured = plan.get("size_measurement") or {}
    from .capabilities import carried_paths
    library = {**library, "contracts": carried_contracts(
        library["contracts"], carried_paths(plan),
        [*(measured.get("inventory") or {}), *(measured.get("excluded_files") or {})])}
    for item in library["contracts"]:
        refs = set(item["capabilities"])
        if not refs or refs <= kept:
            contracts.append(item)
        elif refs & kept:
            selected = sorted(refs & kept)
            contracts.append({"id": _opaque("u", "mixed", item["id"]), "capabilities": selected, "kind": "unknown", "status": "unknown",
                "statement": prompts.text("shared.knowledge.statement.mixed_scope"),
                "evidence_ids": [], "details": {}})
            blocked.append({"code": "mixed_scope_contract", "record_id": item["id"], "capabilities": selected, "excluded_count": len(refs - kept)})
    for item in library["relations"]:
        if item["source"] in kept and item["target"] in kept:
            relations.append(item)
        elif item["source"] in kept and item["kind"] == "required":
            blocked.append({"code": "excluded_required_relationship", "record_id": item["id"], "capabilities": [item["source"]], "excluded_count": 1})
            contracts.append({"id": _opaque("u", "relationship", item["id"]), "capabilities": [item["source"]], "kind": "unknown", "status": "unknown",
                "statement": prompts.text("shared.knowledge.statement.excluded_prerequisite"), "evidence_ids": [], "details": {}})
    used = {eid for item in contracts + relations for eid in item["evidence_ids"]}
    # Evidence identifiers are opaque in the authoring projection, including user enrichment IDs.
    evidence_map = {item["id"]: _opaque("e", "published", item["id"]) for item in library["evidence"] if item["id"] in used}
    def publish_record(item):
        return {**item, "evidence_ids": [evidence_map[eid] for eid in item["evidence_ids"]]}
    from .graph_contract import enabled as graph_contract

    graph = graph_contract(plan["manifest"])  # each capability then says whether its interface is fixed
    capabilities = [{"id": n["id"], "label": _text(n["label"]), "description": _text(n.get("description", "")),
                     "parent": n.get("parent"), "depends_on": list(n.get("depends_on", [])),
                     **({"surface": n["surface"]} if graph else {})}
                    for n in plan["manifest"]["capabilities"] if n["id"] in kept]
    result = {"schema_version": 1, "operation": "agent_knowledge_package", "overview": library["overview"],
        "behavior_verified": False,
        "bindings": {"manifest_sha256": plan["manifest_sha256"],
                     "capabilities_sha256": library["capabilities_sha256"],
                     "source_binding": library["source_binding"]},
        "scope": {"kept": sorted(kept), "removed_count": len(plan["selection"]["removed"]), "mode": plan["mode"],
                  "scope_policy": plan["scope_policy"]},
        "source_budget": author_budget(plan),
        "capabilities": capabilities, "contracts": [publish_record(c) for c in contracts],
        "relations": [publish_record(c) for c in relations],
        "evidence": [{**e, "id": evidence_map[e["id"]]} for e in library["evidence"] if e["id"] in used],
        "blocking_issues": blocked, "limitations": list(LIMITATIONS), "rewrite_policy": rewrite_policy(graph=graph)}
    result["requirement_evidence"] = _requirement_evidence(capabilities, result["contracts"])
    result["package_sha256"] = _digest(result)
    return _package(result)


def _requirement_evidence(capabilities, contracts):
    """Point to semantic facts without treating their presence as verification."""
    result = {}
    for node in capabilities:
        relevant = [c for c in contracts if not c["capabilities"] or node["id"] in c["capabilities"]]
        dimensions = {}
        for dimension, fields in REQUIREMENT_DIMENSIONS.items():
            records = [c for c in relevant if any(c.get("details", {}).get(field) for field in fields)]
            supported = [c for c in records if c["evidence_ids"] and c["status"] in {"extracted", "observed", "reviewed"}]
            dimensions[dimension] = {
                "status": "evidence_available" if supported else "unknown",
                "contract_ids": sorted(c["id"] for c in records),
                "evidence_ids": sorted({e for c in supported for e in c["evidence_ids"]}),
                "verified": False,
                "complete_specification_established": False,
            }
        result[node["id"]] = dimensions
    return result


def _package(value):
    """Validate the public package without access to its source repository."""
    _bounded(value)
    fields = {"schema_version", "operation", "overview", "behavior_verified", "bindings", "scope", "source_budget", "capabilities", "contracts", "relations", "evidence", "blocking_issues", "limitations", "package_sha256", "rewrite_policy", "requirement_evidence"}
    _object(value, fields, "agent knowledge package", fields)
    if isinstance(value["limitations"], list) and EARLIER_LIMITATION in value["limitations"]:
        # Said before anything else is compared: every later check of such a package would fail too.
        # True of every such package, with or without a graph behind it: what marks it is the sentence.
        raise ValueError("This knowledge package was written by an earlier version of nanolize: among its limitations "
                         "it carries a sentence that packages of this version do not (\"" + EARLIER_LIMITATION + "\"), "
                         "and this version reads no package of that version. Use the version that wrote it, or make "
                         "the package again with this one (export_agent_knowledge on a plan made with this version).")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1 or value["operation"] != "agent_knowledge_package" or value["behavior_verified"] is not False:
        raise ValueError("Invalid agent knowledge package")
    if value["package_sha256"] != _digest({k: v for k, v in value.items() if k != "package_sha256"}):
        raise ValueError("Agent knowledge package digest mismatch")
    binding = value["bindings"]
    fields = {"manifest_sha256", "capabilities_sha256", "source_binding"}
    _object(binding, fields, "package bindings", fields)
    for k in ("manifest_sha256", "capabilities_sha256"):
        if not isinstance(binding[k], str) or not _HASH.fullmatch(binding[k]):
            raise ValueError("Invalid package binding digest")
    source = _validate_binding(binding["source_binding"])
    nodes = _list(value["capabilities"], 500, "package capabilities")
    ids = [_id(n.get("id")) for n in nodes if isinstance(n, dict)]
    if not ids or len(ids) != len(nodes) or len(ids) != len(set(ids)):
        raise ValueError("Invalid package capability identifiers")
    for n in nodes:
        _object(n, {"id", "label", "description", "parent", "depends_on", "surface"}, "package capability", {"id", "label", "description", "parent", "depends_on"})
        _text(n["label"]); _text(n["description"])
        if n.get("surface", "external") not in ("external", "internal"):
            raise ValueError("Invalid package capability surface")
        if n["parent"] is not None and n["parent"] not in ids:
            raise ValueError("Package references an excluded parent")
        _refs(n["depends_on"], ids, "package dependencies")
    scope = value["scope"]
    _object(scope, {"kept", "removed_count", "mode", "scope_policy"}, "package scope", {"kept", "removed_count", "mode", "scope_policy"})
    if _refs(scope["kept"], ids, "scope") != sorted(ids) or type(scope["removed_count"]) is not int or not 0 <= scope["removed_count"] <= 500 or scope["mode"] != "rewrite" or scope["scope_policy"] != "explicit":
        raise ValueError("Invalid package scope")
    if validate_budget(value["source_budget"]).get("metric") != "tokens":
        raise ValueError("Knowledge packages need a token source budget")
    understanding = {"graph_sha256": source["graph_sha256"], "source": source} if source else None
    normalize_knowledge({"schema_version": 1, "overview": value["overview"], "source_binding": source,
                         "capabilities_sha256": binding["capabilities_sha256"], "contracts": value["contracts"], "relations": value["relations"], "evidence": value["evidence"]}, ids, understanding)
    graph = _graph_package(value)
    if any(("surface" in n) != graph for n in nodes):
        raise ValueError("Package capabilities must all state their surface, or none")
    if value["rewrite_policy"] != rewrite_policy(graph=graph):
        raise ValueError("Knowledge rewrite policy is missing or altered")
    if value["requirement_evidence"] != _requirement_evidence(nodes, value["contracts"]):
        raise ValueError("Knowledge requirement evidence is missing or altered")
    for e in value["evidence"]:
        if not re.fullmatch(r"e-[a-f0-9]{24}", e["id"]):
            raise ValueError("Agent evidence identifiers must be opaque")
    for issue in _list(value["blocking_issues"], MAX_CONTRACTS + MAX_RELATIONS, "blocking issues"):
        _object(issue, {"code", "record_id", "capabilities", "excluded_count"}, "blocking issue", {"code", "record_id", "capabilities", "excluded_count"})
        if not isinstance(issue["code"], str) or issue["code"] not in {"mixed_scope_contract", "excluded_required_relationship"}:
            raise ValueError("Invalid knowledge blocking issue")
        _id(issue["record_id"]); _refs(issue["capabilities"], ids, "blocked capabilities")
        if type(issue["excluded_count"]) is not int or not 1 <= issue["excluded_count"] <= 500:
            raise ValueError("Invalid excluded capability count")
    if value["limitations"] != LIMITATIONS:
        raise ValueError("Knowledge package limitations are missing or altered")
    return json.loads(_json(value))


def query_knowledge(package, capability_id=None, query=None, limit=20):
    """Return all global requirements and a bounded relevance slice, never source."""
    package = _package(package)
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Knowledge query limit must be between 1 and 100")
    ids = {n["id"] for n in package["capabilities"]}
    if capability_id is not None and (not isinstance(capability_id, str) or capability_id not in ids):
        raise ValueError("Unknown selected capability")
    if query is not None and (not isinstance(query, str) or len(query) > 1000):
        raise ValueError("Knowledge query must be bounded text")
    words = (query or "").casefold().split()
    globals_ = [c for c in package["contracts"] if not c["capabilities"]]
    matching = [c for c in package["contracts"] if c["capabilities"] and (capability_id is None or capability_id in c["capabilities"])
                and all(w in _json(c).casefold() for w in words)]
    matches = matching[:limit]
    capids = {capability_id} if capability_id else {c for m in matches for c in m["capabilities"]}
    rels = [r for r in package["relations"] if r["source"] in capids or r["target"] in capids]
    evidence_ids = {eid for c in globals_ + matches + rels[:limit] for eid in c["evidence_ids"]}
    evidence = [e for e in package["evidence"] if e["id"] in evidence_ids]
    result = {"schema_version": 1, "operation": "knowledge_query", "package_sha256": package["package_sha256"],
            "global_contracts": globals_, "matches": matches, "relations": rels[:limit], "evidence": evidence,
            "blocking_issues": package["blocking_issues"][:limit],
            "matched_contracts": len(matching), "blocking_issue_count": len(package["blocking_issues"]),
            "scope_blocked": bool(package["blocking_issues"]), "global_contracts_truncated": False,
            "full_package_files": ["index.json", *_FILES],
            "limitations": ["All global requirements are included regardless of the query. Unreturned records remain binding; read the fixed full_package_files for the complete selected package. Retrieval is not a scope change.", *LIMITATIONS[:3]],
            "rewrite_policy": package["rewrite_policy"], "source_budget": package["source_budget"]}
    # Keep the queried capability's unknowns even when no contract matches.
    relevant_ids = sorted({capability_id} if capability_id else capids)
    result["requirement_evidence"] = {
        cap: {dimension: {"status": item["status"], "verified": False,
                          "complete_specification_established": False,
                          "contract_count": len(item["contract_ids"]), "evidence_count": len(item["evidence_ids"])}
              for dimension, item in package["requirement_evidence"][cap].items()}
        for cap in relevant_ids[:20]}
    result["omitted_requirement_capabilities"] = max(0, len(relevant_ids) - 20)
    # Preserve all global obligations, then fit optional retrieval material into a
    # hard byte budget. Counts make every omitted record explicit.
    for field in ("evidence", "relations", "matches", "blocking_issues"):
        while result[field] and len(_json(result).encode()) > MAX_QUERY_BYTES - 2048:
            result[field].pop()
    result.update(returned_contracts=len(result["matches"]),
                  omitted_contracts=len(matching) - len(result["matches"]),
                  omitted_relations=len(rels) - len(result["relations"]),
                  omitted_evidence=len(evidence_ids) - len(result["evidence"]),
                  omitted_blocking_issues=len(package["blocking_issues"]) - len(result["blocking_issues"]))
    result["truncated"] = any(result.get(k, 0) > 0 for k in ("omitted_contracts", "omitted_relations", "omitted_evidence", "omitted_blocking_issues", "omitted_requirement_capabilities"))
    return result


def _graph_package(package):
    """Whether a package was compiled from a graph-contract manifest: its capabilities state their surface."""
    return any(isinstance(n, dict) and "surface" in n for n in package["capabilities"])


def _overview(package):
    authoring_policy = "\n" + prompts.render(
        "author.knowledge.authoring_policy",
        instructions="\n".join("- " + s for s in policy_instructions(advisory=True, graph=_graph_package(package))),
    ) + "\n"
    return prompts.render(
        "author.knowledge.overview", overview=package["overview"],
        capability_count=len(package["capabilities"]), package_sha256=package["package_sha256"],
        blocking_count=len(package["blocking_issues"]),
        limitations="\n".join("- " + s for s in LIMITATIONS), authoring_policy=authoring_policy,
    )


def write_knowledge_package(package, output_dir):
    """Write a compiled package to an exclusive fixed-file directory; no existing paths are replaced."""
    target = Path(output_dir).expanduser().absolute()
    if redirected(target):
        raise ValueError("Knowledge output paths cannot use symbolic links")
    payloads = {"overview.md": _overview(package).encode(),
                "capabilities.json": (_json(package["capabilities"]) + "\n").encode()}
    for field in ("contracts", "relations", "evidence"):
        payloads[field + ".jsonl"] = "".join(_json(item) + "\n" for item in package[field]).encode()
    hashes = {name: hashlib.sha256(body).hexdigest() for name, body in payloads.items()}
    metadata = {k: v for k, v in package.items() if k not in {"capabilities", "contracts", "relations", "evidence"}}
    index = {"schema_version": 1, "operation": "agent_knowledge_index", "package": metadata,
             "files": {name: {"sha256": hashes[name], "bytes": len(body)} for name, body in payloads.items()},
             "counts": {key: len(package[key]) for key in ("capabilities", "contracts", "relations", "evidence")}}
    payloads["index.json"] = (_json(index) + "\n").encode()
    if sum(map(len, payloads.values())) > MAX_BYTES:
        raise ValueError("Knowledge directory exceeds the size limit")
    target.mkdir(mode=0o700)  # Atomic exclusive claim; parents must already exist.
    for name, body in payloads.items():
        descriptor = os.open(target / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(body)
    return {"schema_version": 1, "operation": "knowledge_package_written", "output_dir": str(target),
            "index_path": str(target / "index.json"), "package_sha256": package["package_sha256"],
            "index_sha256": hashlib.sha256(payloads["index.json"]).hexdigest(),
            "files": {name: hashlib.sha256(body).hexdigest() for name, body in payloads.items()}}


def read_knowledge_package(path):
    """Read fixed files with size/digest validation, refusing links and devices."""
    root = Path(path).expanduser().absolute()
    if redirected(root) or not root.is_dir():
        raise ValueError("Knowledge directory must be an ordinary directory")
    if {p.name for p in root.iterdir()} != set(_FILES) | {"index.json"}:
        raise ValueError("Knowledge directory has missing or unexpected files")
    total = 0
    def read(name):
        nonlocal total
        descriptor = os.open(root / name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_BYTES:
                raise ValueError("Knowledge files must be bounded ordinary non-linked files")
            with os.fdopen(descriptor, "rb", closefd=False) as handle:
                body = handle.read(MAX_BYTES + 1)
        finally:
            os.close(descriptor)
        total += len(body)
        if total > MAX_BYTES:
            raise ValueError("Knowledge package exceeds the size limit")
        return body
    try:
        index = loads_strict(read("index.json"))
        _object(index, {"schema_version", "operation", "package", "files", "counts"}, "knowledge index", {"schema_version", "operation", "package", "files", "counts"})
        if type(index["schema_version"]) is not int or index["schema_version"] != 1 or index["operation"] != "agent_knowledge_index" or not isinstance(index["files"], dict) or set(index["files"]) != set(_FILES):
            raise ValueError("Invalid knowledge index")
        bodies = {}
        for name in _FILES:
            body = read(name)
            metadata = index["files"][name]
            if not isinstance(metadata, dict) or metadata != {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}:
                raise ValueError("Knowledge file digest mismatch")
            bodies[name] = body
        if not isinstance(index["package"], dict):
            raise ValueError("Knowledge index package must be an object")
        package = dict(index["package"])
        if set(package) & {"capabilities", "contracts", "relations", "evidence"}:
            raise ValueError("Knowledge index duplicates record payloads")
        package["capabilities"] = loads_strict(bodies["capabilities.json"])
        for field in ("contracts", "relations", "evidence"):
            package[field] = [loads_strict(line) for line in bodies[field + ".jsonl"].splitlines() if line.strip()]
        if index["counts"] != {k: len(package[k]) for k in ("capabilities", "contracts", "relations", "evidence")}:
            raise ValueError("Knowledge record counts mismatch")
        package = _package(package)
        if bodies["overview.md"] != _overview(package).encode():
            raise ValueError("Knowledge overview differs from its package")
        return package
    except OSError as error:
        raise ValueError("Cannot read an ordinary knowledge package") from error
