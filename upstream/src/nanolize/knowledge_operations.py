# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared CLI/MCP adapters for source-bound, non-executable agent knowledge."""

from __future__ import annotations

from pathlib import Path

from .records import redirected


def _destination(value, *, root=None, json_file=False):
    """Preflight a new artifact without following output-directory symlinks."""
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Knowledge output requires a new path")
    path = Path(value).expanduser().absolute()
    if json_file and path.suffix.lower() != ".json":
        raise ValueError("Knowledge manifest output must use a .json extension")
    if redirected(path):
        raise ValueError("Knowledge output must not traverse symlinks")
    if path.exists():
        raise ValueError("Knowledge output already exists; choose a new path")
    if root is not None:
        source = Path(root).expanduser().resolve()
        resolved = path.resolve()
        if resolved.is_relative_to(source) and not resolved.is_relative_to(source / ".nanolize"):
            raise ValueError("Write knowledge artifacts outside the target repository or inside its .nanolize directory")
    return path


def build_agent_knowledge(path, manifest, enrichment=None, output_path=None):
    """Validate live source ownership, then attach a declarative knowledge library."""
    from .capabilities import plan_capabilities
    from .knowledge import build_knowledge
    from .verification import _write_json

    destination = (_destination(output_path, root=path, json_file=True)
                   if output_path is not None else None)
    canonical = plan_capabilities(path, manifest)["manifest"]
    library = build_knowledge(canonical, enrichment=enrichment)
    updated = {**canonical, "knowledge": library}
    result = {
        "schema_version": 1,
        "operation": "agent_knowledge_build",
        "manifest": updated,
        "library": library,
        "summary": {
            "capability_count": len(updated["capabilities"]),
            "contract_count": len(library["contracts"]),
            "relation_count": len(library["relations"]),
            "evidence_count": len(library["evidence"]),
            "behavior_verified": False,
        },
    }
    if destination is not None:
        _write_json(destination, updated)
        result["manifest_path"] = str(destination)
    return result


def export_agent_knowledge(plan, output_path):
    """Compile a consistent frozen scope and write a new agent knowledge directory.

    Compilation validates the complete frozen plan against its original inventory;
    it does not import or run the original project or any knowledge content.
    """
    from .knowledge import compile_knowledge, write_knowledge_package

    if not isinstance(plan, dict):
        raise ValueError("Knowledge export requires a frozen capability plan object")
    destination = _destination(output_path, root=plan.get("root"))
    package = compile_knowledge(plan)
    receipt = write_knowledge_package(package, destination)
    return {**receipt, "schema_version": 1, "operation": "agent_knowledge_export",
            "package": package}


def query_agent_knowledge(package, capability_id=None, query=None, limit=20):
    """Read a bounded knowledge query; records are project data, never commands."""
    from .knowledge import query_knowledge, read_knowledge_package

    if isinstance(package, (str, Path)):
        package = read_knowledge_package(package)
    elif not isinstance(package, dict):
        raise ValueError("Knowledge query requires a package object or package directory")
    return query_knowledge(package, capability_id=capability_id, query=query, limit=limit)
