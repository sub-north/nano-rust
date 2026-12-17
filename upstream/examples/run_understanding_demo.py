# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind a reviewed manifest to a recorded structure index, select a scope and verify a nano edition.

This creates and edits only its own disposable Git repository of the sample project in
``examples/structure_index``. It does not build an index (the recorded one is loaded), start
the indexing tool, call a model, download dependencies, or train anything.
"""
from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from tempfile import mkdtemp

from nanolize.capability_verification import capture_capability_baseline, verify_capability_scope
from nanolize.understanding import bind_understanding

EXAMPLES = Path(__file__).resolve().parent
# What the selection keeps: the public names, the shapes and their registry. The shapes are shared:
# the registry that stays and the rendering that goes both use them.
RETAINED = {"shapes/__init__.py", "shapes/base.py", "shapes/circle.py", "shapes/square.py", "shapes/units.py",
            "shapes/registry.py", "shapes/plugins/__init__.py", "shapes/plugins/builtin.py"}
REMOVED = ("shapes/render.py", "shapes/draw.py", "tools/report.py", "shapes/native/area.cpp", "shapes/native/area.h",
           "scripts/build.sh")
# The advisory size target, in percent of the original's source and configuration tokens. The sample
# project is small and plain: what goes is three optional capabilities and the prose, about 47%.
RETAIN = 60
# A fixed synthetic candidate, constructed without reading original bodies.
CANDIDATE = {
    "shapes/__init__.py": (
        "from .base import Shape\nfrom .circle import Circle\nfrom .square import Square\n"
        "from .registry import create, register\nfrom . import plugins\nfrom .units import *\n\n"
        "__all__ = [\"Shape\", \"Circle\", \"Square\", \"create\", \"register\"]\n"),
    "shapes/base.py": (
        "class Shape:\n    def __init__(self, name):\n        self.name = name\n\n"
        "    def area(self):\n        raise NotImplementedError\n\n"
        "    def describe(self):\n        return \"%s with area %.2f\" % (self.name, self.area())\n"),
    "shapes/circle.py": (
        "from math import pi\n\nfrom .base import Shape\n\n\nclass Circle(Shape):\n"
        "    def __init__(self, radius):\n        super().__init__(\"circle\")\n        self.radius = radius\n\n"
        "    def area(self):\n        return pi * self.radius ** 2\n"),
    "shapes/square.py": (
        "from .base import Shape\nfrom .units import to_metres\n\n\nclass Square(Shape):\n"
        "    def __init__(self, side):\n        super().__init__(\"square\")\n        self.side = to_metres(side)\n\n"
        "    def area(self):\n        return self.side ** 2\n"),
    "shapes/units.py": "MILLIMETRES = 0.001\n\n\ndef to_metres(value, unit=1.0):\n    return value * unit\n",
    "shapes/registry.py": (
        "REGISTRY = {}\n\n\ndef register(name, factory):\n    REGISTRY[name] = factory\n    return factory\n\n\n"
        "def create(name, *args):\n    return REGISTRY[name](*args)\n"),
    "shapes/plugins/__init__.py": "from . import builtin\n",
    "shapes/plugins/builtin.py": (
        "from ..circle import Circle\nfrom ..registry import register\nfrom ..square import Square\n\n"
        "register(\"circle\", Circle)\nregister(\"square\", Square)\n"),
}


def _sample():
    """The sample project's helpers, read from their file: no bytecode is left beside the fixture."""
    path = EXAMPLES / "structure_index" / "sample.py"
    module = types.ModuleType("nanolize_structure_index_sample")
    module.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    return module


sample = _sample()


def _cli(*args):
    process = subprocess.run([sys.executable, "-m", "nanolize", *map(str, args), "--json"],
        capture_output=True, text=True, timeout=60)
    if process.returncode:
        raise RuntimeError(process.stdout + process.stderr)
    return json.loads(process.stdout)


def _bind(project, reviewed, index):
    bound = bind_understanding(project, reviewed, index)
    if bound.get("status") == "unbound":
        raise RuntimeError("The sample manifest could not be bound: " + json.dumps(bound))
    return bound


def main():
    workspace = Path(mkdtemp(prefix="nanolize-understanding-demo-"))
    project = workspace / "shapes"
    commit = sample.repository(project)
    artifacts = project / ".nanolize/understanding-demo"
    artifacts.mkdir(parents=True)
    # The recorded index, as a build at this commit leaves it. No indexing tool runs here.
    index = sample.load_index(artifacts / "codegraph.db", commit)
    reviewed = sample.manifest(sys.executable)
    (artifacts / "reviewed-manifest.json").write_text(json.dumps(reviewed, indent=2) + "\n")

    bound = _bind(project, reviewed, index)
    manifest, block = bound["manifest"], bound["manifest"]["understanding"]
    if _bind(project, reviewed, index)["manifest"] != manifest:
        raise RuntimeError("Binding the same manifest to the same index twice gave two results")
    if [node["id"] for node in manifest["capabilities"]] != [node["id"] for node in reviewed["capabilities"]]:
        raise RuntimeError("Binding changed the capabilities")
    related = {(relation["source"], relation["target"]) for relation in block["relations"]}
    if not {("api", "geometry"), ("api", "registry"), ("registry", "geometry"), ("render", "geometry")} <= related:
        raise RuntimeError("Expected relations are missing from the bound manifest: " + json.dumps(sorted(related)))
    manifest_path = artifacts / "capabilities.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    (artifacts / "binding-report.json").write_text(json.dumps(bound["report"], indent=2) + "\n")

    proposed = _cli("plan", project, "--capabilities", manifest_path, "--retain", RETAIN,
        "--output", artifacts / "proposed-plan.json", "--html", artifacts / "scope.html")
    selection = {"schema_version": 3, "manifest_sha256": proposed["manifest_sha256"],
        "retain_percent": RETAIN, "locked": [], "excluded": ["native", "render", "report"]}
    selection_path = artifacts / "selection.json"
    selection_path.write_text(json.dumps(selection, indent=2) + "\n")
    plan = _cli("plan", project, "--capabilities", manifest_path,
        "--selection", selection_path, "--output", artifacts / "plan.json")
    if plan["excluded"] != selection["excluded"] or plan["selection"] != proposed["selection"]:
        raise RuntimeError("Exported selection did not preserve explicit exclusions")
    if set(plan["selection"]["retained_files"]) != RETAINED:
        raise RuntimeError("Expected the public names, the shapes and their registry")
    original_checks = {p: p.read_bytes() for p in (project / "tests").rglob("*.py")}
    baseline = capture_capability_baseline(project, plan, allow_execution=True)
    if baseline["verification_status"] != "ready":
        raise RuntimeError("Original checks did not establish a usable baseline")
    for name in REMOVED:
        (project / name).unlink()
    for name, text in CANDIDATE.items():
        (project / name).write_text(text)
    sample.git(project, "add", "-u")
    sample.git(project, "commit", "-q", "-m", "Retire the optional rendering, report command and native helper")
    verified = verify_capability_scope(project, baseline["baseline_path"], allow_execution=True)
    (artifacts / "verification.json").write_text(json.dumps(verified, indent=2) + "\n")
    if verified["status"] != "checks_passed" or verified["budget_status"] != "met":
        raise RuntimeError("Selected behavior or actual budget failed: " + json.dumps({
            "status": verified["status"], "issues": verified.get("issues"),
            "report": str(artifacts / "verification.json")}))
    ledger = verified["obligation_ledger"]["summary"]
    if not ledger["complete"]:
        raise RuntimeError("Retained fixture obligations are incomplete: " + json.dumps(ledger))
    if any(p.read_bytes() != content for p, content in original_checks.items()):
        raise RuntimeError("Original tests changed")
    print(json.dumps({"recorded_structure_index_fixture": True, "indexer_or_model_executed": False,
        "workspace": str(workspace), "repository": str(project),
        "bound_manifest": str(manifest_path), "binding_report": str(artifacts / "binding-report.json"),
        "understanding": {"provider": block["provider"], "tool": block["tool"], "coverage": block["coverage"],
                          "relations": [{key: relation[key] for key in ("source", "target", "counts", "from_init", "modules")}
                                        for relation in block["relations"]]},
        "bound_twice_identical": True,
        "scope_html": proposed["html_path"], "verification": str(artifacts / "verification.json"),
        "selection_round_trip_preserved": True, "shared_source_retained": True,
        "original_test_files_unchanged": True, "status": verified["status"],
        "budget_status": verified["budget_status"], "obligation_ledger": ledger,
        "actual_size": verified["actual_size"],
        "check_groups": verified["tests"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
