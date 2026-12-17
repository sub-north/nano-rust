# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise scoped planning, optional-feature removal, and a retained regression."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from tempfile import mkdtemp

from nanolize.capabilities import discover_capabilities, plan_capabilities
from nanolize.capability_verification import capture_capability_baseline, verify_capability_scope
from nanolize.viewer import write_capability_view


def main() -> int:
    fixture = Path(__file__).resolve().parent / "capability_project"
    # Keep the isolated project and generated HTML available for review after the run.
    # No caller-supplied tree is accepted, edited, or cleaned by this demonstration.
    project = Path(mkdtemp(prefix="nanolize-capability-demo-"))
    shutil.copytree(
        fixture, project, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    artifacts = project / ".nanolize" / "demo"
    artifacts.mkdir(parents=True)
    # This is owner planning metadata, not runtime configuration. Relocate it
    # before the original inventory/baseline, so both arms use the same boundary.
    owner_manifest = artifacts / "capabilities.json"
    (project / "capabilities.json").rename(owner_manifest)
    print(f"Demo workspace: {project}", flush=True)

    discovery = discover_capabilities(project)
    (artifacts / "discovery.json").write_text(json.dumps(discovery, indent=2) + "\n")
    # The fixture's semantic map is authored by a person/agent, not inferred from directories.
    manifest = json.loads(owner_manifest.read_text())
    for check in manifest["checks"]:
        check["argv"][0] = sys.executable
        check["compare"] = "output"
    plan = plan_capabilities(project, manifest, retain_percent=50, excluded=["report"])
    if plan["status"] != "rewrite_planned" or set(plan["selection"]["removed"]) != {"report"}:
        raise RuntimeError("Expected explicit exclusions to retire only Markdown reporting")
    if "shared.py" not in plan["selection"]["retained_files"]:
        raise RuntimeError("The required core's shared dependency was not retained")
    (artifacts / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    planned_view = write_capability_view(plan, artifacts / "planned.html")

    original_tests = {path: path.read_bytes() for path in (project / "tests").glob("*.py")}
    baseline = capture_capability_baseline(project, plan, allow_execution=True)
    if baseline["verification_status"] != "ready":
        raise RuntimeError("The original scoped baseline is not ready: " + json.dumps(baseline))
    retired_baseline = next(
        item for item in baseline["checks"] if item["name"] == "original-reporting"
    )
    if retired_baseline["status"] != "not_run":
        raise RuntimeError("Scoped baseline capture must not execute the retired check")
    baseline_path = baseline["baseline_path"]
    # This is the host's explicit edit to its disposable example, never a planner action.
    (project / "report.py").unlink()
    valid = verify_capability_scope(project, baseline_path, allow_execution=True)
    if valid["status"] != "checks_passed":
        raise RuntimeError("Optional deletion was not accepted: " + json.dumps(valid))
    reporting = next(item for item in valid["checks"] if item["name"] == "original-reporting")
    if reporting["status"] != "out_of_scope" or reporting["current"]["status"] != "not_run":
        raise RuntimeError("The retired original check must not be reported as passed")
    if valid["budget_status"] != "met" or not valid["actual_size"]["target_met"]:
        raise RuntimeError("The actual candidate did not meet the planned source/configuration token budget")
    (artifacts / "verified.json").write_text(json.dumps(valid, indent=2) + "\n")
    verified_view = write_capability_view(plan, artifacts / "verified.html", verification=valid)

    core_path = project / "core.py"
    valid_core = core_path.read_text()
    if valid_core.count("count >= minimum") != 1:
        raise RuntimeError("The demonstration's regression seam changed unexpectedly")
    try:
        core_path.write_text(valid_core.replace("count >= minimum", "count > minimum"))
        regressed = verify_capability_scope(project, baseline_path, allow_execution=True)
        if regressed["status"] != "regressed":
            raise RuntimeError("Retained regression was not detected: " + json.dumps(regressed))
        (artifacts / "regressed.json").write_text(json.dumps(regressed, indent=2) + "\n")
        write_capability_view(plan, artifacts / "regressed.html", verification=regressed)
    finally:
        core_path.write_text(valid_core)
    if any(path.read_bytes() != original for path, original in original_tests.items()):
        raise RuntimeError("The demonstration's original checks were changed")

    print(
        json.dumps(
            {
                "example": "capability_project",
                "synthetic": True,
                "workspace": str(project),
                "planned_html": planned_view,
                "verified_html": verified_view,
                "estimated_retained_percent": plan["selection"]["retained_percent"],
                "actual_source_size": valid["actual_size"],
                "optional_feature_deletion": valid["status"],
                "budget_status": valid["budget_status"],
                "retained_feature_regression": regressed["status"],
                "check_group_results": valid["tests"],
                "original_check_files_unchanged": True,
                "final_workspace_restored_to_valid_candidate": True,
                "real_project_benchmark": False,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
