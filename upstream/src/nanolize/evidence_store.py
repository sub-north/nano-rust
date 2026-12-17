# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Content-bound, static discovery views; cached facts never certify behavior.

The legacy discovery API stays complete. These views retain its facts locally
and return small summaries or filtered pages. Cache hits revalidate repository
fingerprints; they do not import targets or reuse execution/verification results.
"""

from __future__ import annotations

import ast
import hashlib
import json
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .capabilities import _normalize_manifest, _selector, discover_capabilities
from .check_scope import _imports, designed, node_source, parsed
from .records import canonical as _json, digest as _digest, read_json, redirected, write_bytes
from .repository import collect_snapshot

SCHEMA_VERSION = 1
OPERATION_CONTRACT_VERSION = "nanolize.static-evidence.v1"
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_PAGE_SIZE = 200
SECTIONS = {"source", "symbol", "import", "registration", "documentation", "test", "legacy"}


def _copy(value):
    try:
        return json.loads(_json(value))
    except (TypeError, ValueError) as exc:
        raise ValueError("Evidence identity inputs must be finite JSON values") from exc


def _parser_identity():
    # Source digests cover parser/policy changes even in an unreleased checkout.
    directory = Path(__file__).parent
    return {"python": list(sys.version_info[:3]), "implementation": sys.implementation.name,
            "platform": platform.platform(),
            "modules": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                        for name in ("evidence_store.py", "repository.py", "python_analysis.py",
                                     "capabilities.py", "check_scope.py")}}


def _scope(root, scope):
    return _selector(root, scope)


def _within(path, scope):
    return scope == "." or path == scope or path.startswith(scope + "/")


def _identity(snapshot, request):
    source = {key: snapshot[key] for key in
              ("schema_version", "root", "repository_id", "git_head", "files", "complete",
               "warnings")}
    return {"schema_version": SCHEMA_VERSION,
            "operation_contract_version": OPERATION_CONTRACT_VERSION,
            "operation_contract_digest": _operation_digest(),
            "source_sha256": _digest(source), "git_head": snapshot["git_head"],
            "repository_id": snapshot["repository_id"],
            "scope": request["scope"], "request_sha256": _digest(request),
            "parser_environment": _parser_identity()}


def _operation_digest():
    # The current core contract is checked again on inspect/cache restore. A
    # digest copied from a saved request cannot establish current compatibility.
    from .operations import operation_contract_digest

    return operation_contract_digest()


def _store(root, store_dir, *, create=False):
    directory = Path(store_dir).expanduser() if store_dir is not None else root / ".nanolize/evidence"
    if not directory.is_absolute():
        directory = root / directory
    # Never let a target-controlled symlink redirect cache reads or writes.
    if redirected(directory):
        raise ValueError("Evidence stores cannot follow symbolic links")
    directory = directory.resolve()
    if directory.is_relative_to(root) and not directory.is_relative_to(root / ".nanolize"):
        raise ValueError("Repository-local evidence stores must be under .nanolize")
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    return directory


def _read(path):
    try:
        return read_json(path, limit=MAX_ARTIFACT_BYTES)
    except OSError as exc:
        raise ValueError("Evidence artifact is missing or unreadable") from exc


def _write(path, value):
    if path.is_symlink():
        raise ValueError("Evidence stores cannot follow symbolic links")
    data = _json(value).encode()
    if len(data) > MAX_ARTIFACT_BYTES:
        raise ValueError("Evidence artifact exceeds the storage limit")
    # Atomic replacement keeps concurrent static discoveries from leaving half JSON.
    write_bytes(path, data)


def _load(directory, evidence_id):
    if not isinstance(evidence_id, str) or not re.fullmatch(r"evidence-[0-9a-f]{64}", evidence_id):
        raise ValueError("Invalid evidence_id")
    artifact = _read(directory / (evidence_id + ".json"))
    try:
        checksum = artifact["artifact_sha256"]
        unsigned = {key: value for key, value in artifact.items() if key != "artifact_sha256"}
        core = {key: artifact[key] for key in ("identity", "request", "content")}
        valid = (artifact["schema_version"] == SCHEMA_VERSION
                 and artifact["operation"] == "static_capability_evidence"
                 and artifact["evidence_id"] == evidence_id
                 and checksum == _digest(unsigned)
                 and evidence_id == "evidence-" + _digest(core))
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("Evidence artifact integrity check failed")
    return artifact


def _snapshot_path(snapshot, path):
    """``path`` as the snapshot names it. No link is followed on the way to it. Its last part may be
    a link where the snapshot itself holds that link as a file, bound to its text (a link to a file
    of the repository, or one test directory's link to another: repository.collect_snapshot): the
    reference is to the link, and nothing has to be followed to name it."""
    root = Path(snapshot["root"])
    name = _selector(root, path, validate_paths=False)
    if "symlink_target" in snapshot["files"].get(name, {}):
        parent = PurePosixPath(name).parent.as_posix()
        if parent != ".":
            _selector(root, parent)
        return name
    return _selector(root, path)


def _reference(snapshot, path, *, line=None, end_line=None, symbol=None, test_node=None):
    root = Path(snapshot["root"])
    path = _snapshot_path(snapshot, path)
    if path not in snapshot["files"]:
        raise ValueError("Evidence reference is absent from the bounded snapshot: " + path)
    result = {"path": path, "sha256": snapshot["files"][path]["sha256"]}
    if line is not None:
        if not (root / path).is_file():
            raise ValueError("Evidence reference names lines of what is no file: " + path)  # a link to a directory
        count = len((root / path).read_bytes().splitlines())
        end_line = line if end_line is None else end_line
        if type(line) is not int or type(end_line) is not int or not 1 <= line <= end_line <= count:
            raise ValueError("Evidence reference has an invalid line range")
        result.update(line=line, end_line=end_line)
    if symbol is not None:
        symbols = snapshot["analysis"].get(path, {}).get("symbols", [])
        if not any(item["name"] == symbol and
                   (line is None or item["line"] == line) for item in symbols):
            raise ValueError("Evidence symbol is not statically defined: " + symbol)
        result["symbol"] = symbol
    if test_node is not None:
        if node_source(test_node) != path:
            raise ValueError("Evidence test node does not match its source")
        # Validate nested node selectors without executing pytest/conftest/imports.
        text = (root / path).read_text(encoding="utf-8")
        # A designed file of a compiled language is no Python to parse: read as the scope audit reads it.
        _imports(parsed(text, path) if designed(path) is not None else ast.parse(text), test_node)
        result["test_node"] = test_node
    return result


def _content(snapshot, discovered, request):
    scope = request["scope"]
    manifest = request["manifest"]
    cap_files, checks, nodes = {}, [], []
    if manifest is not None:
        clean, cap_files, _ = _normalize_manifest(
            manifest, Path(snapshot["root"]), discovered["inventory"])
        nodes, checks = clean["capabilities"], clean["checks"]
        if any(not _within(path, scope) for paths in cap_files.values() for path in paths):
            raise ValueError("Manifest source references must remain inside the evidence scope")
    owners = {}
    for capability, paths in cap_files.items():
        for path in paths:
            owners.setdefault(path, []).append(capability)
    entries = discovered["entrypoints"]["selected"] or [
        item["path"] for item in discovered["entrypoints"]["candidates"]]
    if any(not _within(path, scope) for path in discovered["entrypoints"]["selected"]):
        raise ValueError("Selected entrypoints must remain inside the evidence scope")
    entries = [path for path in entries if _within(path, scope)]
    imports = discovered["static_evidence"]["imports"]
    edges = {}
    for item in imports:
        edges.setdefault(item["path"], set()).update(item["local_targets"])
    entry_files = {}
    for entry in entries:
        visited, pending = set(), [entry]
        while pending:
            path = pending.pop()
            if path not in visited:
                visited.add(path)
                pending.extend(edges.get(path, ()))
        entry_files[entry] = visited
    records, unknown = [], ["Runtime behavior and semantic capability boundaries are unverified."]
    if manifest is None:
        unknown.append("No capability/check manifest was supplied; mapping remains unknown.")
    if not snapshot["complete"]:
        unknown.append("Bounded repository inspection is incomplete; absent facts are unknown.")

    def add(kind, path=None, *, data=None, reference=None, capabilities=None, check_ids=None,
            truncated=False, status="static"):
        if path is not None and not _within(path, scope):
            return
        record = {"kind": kind, "reference": reference, "data": data or {},
                  "capabilities": sorted(capabilities if capabilities is not None else
                                         owners.get(path, [])),
                  "check_ids": sorted(check_ids or []),
                  "entrypoints": sorted(key for key, paths in entry_files.items() if path in paths),
                  "status": status, "truncated": truncated}
        record["id"] = "ref-" + _digest(record)
        records.append(record)

    # A file outside the scope gets no record, so no reference is made for it either: what cannot
    # be referenced there (a link the scope does not ask about) is no reason to fail the discovery.
    for path, item in sorted(discovered["inventory"].items()):
        if _within(path, scope):
            add("source", path, reference=_reference(snapshot, path), data={"lines": item["lines"]})
    for section, kind in [("symbols", "symbol"), ("imports", "import"),
                          ("registrations", "registration")]:
        for item in discovered["static_evidence"][section]:
            path = item["path"]
            if not _within(path, scope):
                continue
            ref = _reference(snapshot, path, line=item["line"], end_line=item.get("end_line"),
                             symbol=item.get("name") if kind == "symbol" else None)
            add(kind, path, reference=ref, data=item)
    for item in discovered["evidence"]:
        path = item["path"]
        if not _within(path, scope):
            continue
        truncated = len((Path(snapshot["root"]) / path).read_text(errors="replace")) > len(
            item["excerpt"])
        add("documentation", path, reference=_reference(snapshot, path), data=item,
            truncated=truncated)
    for path in discovered["test_files"]:
        if _within(path, scope):
            add("test", path, reference=_reference(snapshot, path),
                data={"coverage": "unknown; static file presence is not executed coverage"})
    for check in checks:
        for node in check.get("test_nodes", []):
            path = node_source(node)
            if not _within(path, scope):
                raise ValueError("Manifest test nodes must remain inside the evidence scope")
            ref = _reference(snapshot, path, test_node=node)
            add("test", path, reference=ref, capabilities=check["capabilities"],
                check_ids=[check["name"]], data={"test_node": node, "coverage": "unverified"})
    for node in nodes:
        for text in node["evidence"]:
            # Legacy prose is retained, never promoted into a resolved source citation.
            add("legacy", data={"text": text}, capabilities=[node["id"]], status="unknown")
    for raw in request["references"]:
        if not isinstance(raw, dict) or set(raw) - {
            "kind", "path", "line", "end_line", "symbol", "test_node", "capabilities", "check_ids"
        }:
            raise ValueError("Structured references contain unsupported fields")
        kind = raw.get("kind", "source")
        if kind not in SECTIONS - {"legacy"}:
            raise ValueError("Structured reference kind must name a static section")
        caps, ids = raw.get("capabilities", []), raw.get("check_ids", [])
        if not isinstance(caps, list) or any(not isinstance(cap, str) or cap not in cap_files
                                             for cap in caps):
            raise ValueError("Structured reference names an unknown capability")
        if not isinstance(ids, list) or any(not isinstance(key, str) or
                                           key not in {c["name"] for c in checks} for key in ids):
            raise ValueError("Structured reference names an unknown check")
        ref = _reference(snapshot, raw.get("path"), **{
            key: raw[key] for key in ("line", "end_line", "symbol", "test_node") if key in raw})
        if "end_line" in raw and "line" not in raw:
            raise ValueError("An evidence end_line requires a starting line")
        if not _within(ref["path"], scope):
            raise ValueError("Structured references must remain inside the evidence scope")
        if kind == "symbol" and "symbol" not in ref:
            raise ValueError("Structured symbol references must identify a defined symbol")
        if kind == "test" and ref["path"] not in discovered["test_files"]:
            raise ValueError("Structured test references must identify an inventoried test file")
        add(kind, ref["path"], reference=ref, capabilities=caps, check_ids=ids)
    # Different static routes may discover the same citation; IDs are content-bound.
    records = list({item["id"]: item for item in records}.values())
    inventory = {p: v for p, v in discovered["inventory"].items() if _within(p, scope)}
    truncated = any(item["truncated"] for item in records) or not snapshot["complete"]
    if len(discovered["evidence"]) == 12:
        unknown.append("Legacy documentation discovery stops at 12 excerpts; more may exist.")
        truncated = True
    selectors = {"capability_ids": [n["id"] for n in nodes],
                 "check_ids": [c["name"] for c in checks], "entrypoints": entries}
    selector_truncated = any(len(values) > 40 for values in selectors.values())
    return {"records": records,
            "selectors": selectors,
            "summary": {"source_files": len(inventory),
                        "source_lines": sum(v["lines"] for v in inventory.values()),
                        "record_count": len(records),
                        "sections": dict(Counter(item["kind"] for item in records)),
                        **{key: values[:40] for key, values in selectors.items()},
                        "selector_counts": {key: len(values) for key, values in selectors.items()},
                        "selectors_truncated": selector_truncated,
                        "complete": snapshot["complete"],
                        "truncated": truncated or selector_truncated, "unknown": unknown,
                        "warnings": snapshot["warnings"],
                        "requires_agent_mapping": discovered["requires_agent_mapping"],
                        "limitations": discovered["limitations"],
                        "next_step": "Inspect focused evidence; static facts do not verify behavior."}}


def _result(artifact, reused):
    return {"schema_version": SCHEMA_VERSION, "operation": "discover_evidence",
            "evidence_id": artifact["evidence_id"], "identity": artifact["identity"],
            "summary": artifact["content"]["summary"],
            "cache": {"reused": reused, "kind": "static_analysis",
                      "cacheable": artifact["content"]["summary"]["complete"],
                      "original_created_at": artifact["created_at"],
                      "source_evidence_id": artifact["evidence_id"],
                      "execution_results_reused": False}}


def discover_evidence(path, *, store_dir=None, scope=".", entrypoints=None, manifest=None,
                      analysis_config=None, references=None):
    """Store static facts and return a bounded summary with stable evidence identity.

    JSON identity inputs are declarations by the host, not execution requests.
    Every inventoried file (including tests/docs/dependencies), working-tree Git
    HEAD, scope, mapping, parser/environment and operation policy binds reuse.
    Only complete static snapshots can be cache hits. Incomplete artifacts remain
    inspectable and explicitly unknown; they are never promoted into verification.
    """
    snapshot = collect_snapshot(path, analyze=False)
    root = Path(snapshot["root"])
    request = _copy({"scope": _scope(root, scope), "entrypoints": entrypoints,
                     "manifest": manifest, "analysis_config": analysis_config,
                     "references": [] if references is None else references})
    if not isinstance(request["references"], list):
        raise ValueError("references must be a list of structured citations")
    identity = _identity(snapshot, request)
    directory = _store(root, store_dir, create=True)
    index = directory / ("snapshot-" + _digest(identity) + ".json")
    if snapshot["complete"] and index.exists():
        pointer = _read(index)
        if not isinstance(pointer, dict) or set(pointer) != {"evidence_id"}:
            raise ValueError("Static snapshot index integrity check failed")
        artifact = _load(directory, pointer["evidence_id"])
        if artifact["identity"] != identity or not artifact["content"]["summary"]["complete"]:
            raise ValueError("Static snapshot identity mismatch")
        return _result(artifact, True)
    snapshot = collect_snapshot(root)
    identity = _identity(snapshot, request)
    index = directory / ("snapshot-" + _digest(identity) + ".json")
    discovered = discover_capabilities(root, entrypoints=entrypoints)
    content = _content(snapshot, discovered, request)
    # Reject races instead of combining references from different source versions.
    after = collect_snapshot(root, analyze=False)
    source_keys = ("schema_version", "root", "repository_id", "git_head", "files")
    if any(after[key] != snapshot[key] for key in source_keys):
        raise ValueError("Repository changed during evidence discovery; retry on a stable source")
    core = {"identity": identity, "request": request, "content": content}
    evidence_id = "evidence-" + _digest(core)
    artifact = {"schema_version": SCHEMA_VERSION, "operation": "static_capability_evidence",
                "evidence_id": evidence_id, "created_at": datetime.now(timezone.utc).isoformat(),
                **core}
    artifact["artifact_sha256"] = _digest(artifact)
    artifact_path = directory / (evidence_id + ".json")
    if artifact_path.exists():
        artifact = _load(directory, evidence_id)
    else:
        _write(artifact_path, artifact)
    if snapshot["complete"]:
        _write(index, {"evidence_id": evidence_id})
    return _result(artifact, False)


def inspect_evidence(path, evidence_id, *, store_dir=None, offset=0, limit=50, query=None,
                     capability=None, entrypoint=None, check_id=None, section=None,
                     expected_identity=None):
    """Read one filtered page; refuse stale, missing or modified source/artifacts.

    Pagination truncation is separate from incomplete source/excerpt coverage.
    Source validation fingerprints the repository; the saved discovery is not
    rerun and no target module/test collector is executed. ``expected_identity``
    optionally asserts the caller's current scope/config/input/contract identity.
    """
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MAX_PAGE_SIZE:
        raise ValueError("offset must be nonnegative and limit must be between 1 and 200")
    if query is not None and (not isinstance(query, str) or len(query) > 500):
        raise ValueError("query must be text of at most 500 characters")
    for label, value in [("capability", capability), ("entrypoint", entrypoint),
                         ("check_id", check_id), ("section", section)]:
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(label + " must be nonempty text")
    if section is not None and section not in SECTIONS:
        raise ValueError("Unknown evidence section")
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Repository path must be a directory")
    artifact = _load(_store(root, store_dir), evidence_id)
    # A complete saved parse remains valid if every byte and parser identity is
    # unchanged. Partial parses keep their warnings by redoing the bounded parse.
    snapshot = collect_snapshot(root, analyze=not artifact["content"]["summary"]["complete"])
    if _identity(snapshot, artifact["request"]) != artifact["identity"]:
        raise ValueError("Evidence source, parser or environment changed; discover a fresh snapshot")
    if expected_identity is not None and _copy(expected_identity) != artifact["identity"]:
        raise ValueError("Evidence scope/config/input/operation identity does not match the caller")
    summary = artifact["content"]["summary"]
    selectors = artifact["content"]["selectors"]
    for value, known, label in [(capability, selectors["capability_ids"], "capability"),
                                (entrypoint, selectors["entrypoints"], "entrypoint"),
                                (check_id, selectors["check_ids"], "check")]:
        if value is not None and value not in known:
            raise ValueError("Unknown " + label + " selector")
    records = [item for item in artifact["content"]["records"]
               if (section is None or item["kind"] == section)
               and (capability is None or capability in item["capabilities"])
               and (entrypoint is None or entrypoint in item["entrypoints"])
               and (check_id is None or check_id in item["check_ids"])
               and (query is None or query.casefold() in _json(item).casefold())]
    page = records[offset:offset + limit]
    next_offset = offset + len(page) if offset + len(page) < len(records) else None
    return {"schema_version": SCHEMA_VERSION, "operation": "inspect_evidence",
            "evidence_id": evidence_id, "parent_evidence_id": evidence_id,
            "identity": artifact["identity"], "original_created_at": artifact["created_at"],
            "records": page, "total": len(records), "offset": offset, "limit": limit,
            "next_offset": next_offset, "truncated": offset > 0 or next_offset is not None,
            "source_complete": summary["complete"], "source_truncated": summary["truncated"],
            "unknown": summary["unknown"], "verification_status": "unverified",
            "reused": True, "execution_results_reused": False}
