# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scope reasons and conservative token attribution from frozen inventories."""
from .capabilities import _closure


def describe_scope(plan):
    nodes = {node["id"]: node for node in plan["capabilities"]}
    kept = set(plan["selection"]["kept"])
    foundations = {key for key, node in nodes.items() if node["required"]}
    core = _closure(nodes, foundations)
    dependencies = {dep for key in kept for dep in nodes[key]["depends_on"]}
    reasons = {key: "not_retained" if key not in kept else
               "foundation" if key in foundations else
               "core_dependency" if key in core else
               "selected_dependency" if key in dependencies else "selected"
               for key in nodes}
    return {"preset": "core" if kept == core else "all" if kept == set(nodes) else "custom",
            "foundations": sorted(foundations), "core": sorted(core),
            "kept": sorted(kept), "removed": sorted(set(nodes) - kept), "reasons": reasons}


def token_attribution(plan, candidate_size):
    """A mapped footprint is an estimate, not exact semantic feature accounting.

    Shared files count once; all original configuration remains in the selected
    estimate. No claim is made that omitted code within shared files was measured.
    """
    original = plan.get("size_measurement", {})
    if not original or not candidate_size:
        return None
    inventory = original["inventory"]
    kept_files = set(plan["selection"]["retained_files"])
    mapped_kept = {path for node in plan["capabilities"] if node["id"] in plan["selection"]["kept"]
                   for path in node["files"]}
    mapped_removed = {path for node in plan["capabilities"] if node["id"] in plan["selection"]["removed"]
                      for path in node["files"]}
    complete = original["complete"] and candidate_size["complete"]
    before = original["total_tokens"] if complete else None
    selected = (sum(item["tokens"] for path, item in inventory.items()
                    if item["category"] == "configuration" or path in kept_files) if complete else None)
    after = candidate_size["total_tokens"] if complete else None
    def delta(a, b):
        return {"tokens": a - b if a is not None and b is not None else None,
                "percent": round(100 * (a - b) / a, 3) if a and b is not None else None}
    return {"metric": "tokens", "tokenizer": original["tokenizer"], "complete": complete,
            "original_total": before, "selected_original_estimate": selected, "candidate_total": after,
            "overall_reduction": delta(before, after),
            "scope_reduction_estimate": delta(before, selected),
            "rewrite_reduction_estimate": delta(selected, after),
            "shared_scope_files": sorted(mapped_kept & mapped_removed),
            "method": "unique_mapped_source_plus_all_original_configuration",
            "estimate_only": bool(plan["selection"]["removed"]),
            "limitations": [
                "Scope and rewrite attribution are mapped-file estimates, not exact semantic savings. Shared files count once and retained/removed code within them cannot be separated.",
                "All original configuration is charged to the retained footprint. Configuration changes appear in the rewrite estimate and may include scope-related savings.",
                "Overall reduction uses the full original as denominator; rewrite reduction uses the selected original estimate. Their percentages must not be added.",
                "Negative reductions indicate growth; incomplete measurements do not establish savings.",
            ]}
