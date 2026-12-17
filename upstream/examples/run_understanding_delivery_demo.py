# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline bound scope -> frozen behavior -> installed wheel -> JSON/HTML delivery.

Running this file authorizes only the explicit commands below in newly created
disposable repositories of the sample project in ``examples/structure_index``. It
downloads no dependencies, calls no model, builds no index (the recorded one is
loaded) and never starts the indexing tool. By default it also demonstrates two
expected failures: changed output despite exit 0, and installation of a missing wheel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import types
from pathlib import Path

from nanolize.capabilities import plan_capabilities
from nanolize.capability_verification import capture_capability_baseline, verify_capability_scope
from nanolize.execution_readiness import require_execution_readiness
from nanolize.understanding import bind_understanding
from nanolize.viewer import write_capability_view
from nanolize.workflow import check_installation, create_run_report


EXAMPLES = Path(__file__).resolve().parent
SCENARIOS = ("success", "behavior-regression", "installation-failure")
WHEEL = "nanolize_shapes-1.0.0-py3-none-any.whl"
# The advisory size target, in percent of the original's source and configuration tokens. The sample
# project is small and plain: what goes is three optional capabilities and the prose, about 47%.
RETAIN = 60
EXCLUDED = ["native", "render", "report"]
# What the selection keeps: the public names, the shapes and their registry.
RETAINED = {"shapes/__init__.py", "shapes/base.py", "shapes/circle.py", "shapes/square.py", "shapes/units.py",
            "shapes/registry.py", "shapes/plugins/__init__.py", "shapes/plugins/builtin.py"}
REMOVED = ("shapes/render.py", "shapes/draw.py", "tools/report.py", "shapes/native/area.cpp", "shapes/native/area.h",
           "scripts/build.sh")
# Fixed synthetic writer: candidate sources constructed without reading original bodies. {pi} is the
# constant a circle's area is computed with; the regression scenario writes a shorter one.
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
        "{pi}\n\nfrom .base import Shape\n\n\nclass Circle(Shape):\n"
        "    def __init__(self, radius):\n        super().__init__(\"circle\")\n        self.radius = radius\n\n"
        "    def area(self):\n        return pi * self.radius ** 2\n"),
    "shapes/square.py": (
        "from .base import Shape\nfrom .units import to_metres\n\n\nclass Square(Shape):\n"
        "    def __init__(self, side):\n        super().__init__(\"square\")\n        self.side = to_metres(side)\n\n"
        "    def area(self):\n        return self.side ** 2\n"),
    "shapes/units.py": "MILLIMETRES = 0.001\n\n\ndef to_metres(value, unit=1.0):\n    return value * unit\n",
    "shapes/registry.py": (
        "REGISTRY = {{}}\n\n\ndef register(name, factory):\n    REGISTRY[name] = factory\n    return factory\n\n\n"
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


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


_git = sample.git


def _test_hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((root / "tests").rglob("*.py"))}


def installation_checks(missing_wheel=False):
    """Explicit offline commands, always using the workflow's fresh interpreter."""
    artifact = "missing-1.0.0-py3-none-any.whl" if missing_wheel else WHEEL
    return [
        {"name": "build-candidate-wheel", "argv": [
            "{python}", "-I", "{repo}/tests/delivery/build_wheel.py", "{repo}",
            "{environment}/artifacts"], "timeout": 30},
        {"name": "install-candidate-wheel", "argv": [
            "{python}", "-I", "-m", "pip", "--isolated", "install", "--no-index",
            "--no-deps", "--no-cache-dir", "--disable-pip-version-check",
            "{environment}/artifacts/" + artifact], "timeout": 60},
        {"name": "smoke-installed-code", "argv": [
            "{python}", "-I", "{repo}/tests/delivery/smoke_installed.py", "{repo}",
            "{environment}"], "runtime": {
                "python": True, "modules": ["shapes"],
                "allowed_roots": ["{environment}"]}, "timeout": 30},
    ]


def _scenario(root, scenario):
    original_commit = sample.repository(root)
    artifacts = root / ".nanolize/delivery-demo"
    artifacts.mkdir(parents=True)
    # The recorded index, as a build at this commit leaves it. No indexing tool runs here.
    index = sample.load_index(artifacts / "codegraph.db", original_commit)
    reviewed = sample.manifest(sys.executable)
    _write(artifacts / "reviewed-manifest.json", reviewed)
    bound = bind_understanding(root, reviewed, index)
    if bound.get("status") == "unbound":
        raise RuntimeError("The sample manifest could not be bound: " + json.dumps(bound))
    _write(artifacts / "binding-report.json", bound["report"])
    manifest = bound["manifest"]
    block = manifest["understanding"]
    _write(artifacts / "capabilities.json", manifest)
    proposed = plan_capabilities(root, manifest, retain_percent=RETAIN, excluded=EXCLUDED)
    selection_path = _write(artifacts / "confirmed-selection.json", {
        "schema_version": 3, "manifest_sha256": proposed["manifest_sha256"],
        "retain_percent": RETAIN, "locked": proposed["locked"], "excluded": proposed["excluded"],
    })
    # An explicit host choice for this fixture, not automatic approval of a real repo.
    confirmed = json.loads(selection_path.read_text())
    plan = plan_capabilities(root, manifest, confirmed["retain_percent"],
                             locked=confirmed["locked"], excluded=confirmed["excluded"])
    if confirmed["manifest_sha256"] != plan["manifest_sha256"] or plan["selection"] != proposed["selection"]:
        raise RuntimeError("Confirmed selection differs from the reviewed scope")
    if set(plan["selection"]["retained_files"]) != RETAINED:
        raise RuntimeError("Expected the public names, the shapes and their registry")
    _write(artifacts / "plan.json", plan)
    write_capability_view(plan, artifacts / "scope.html")
    readiness = require_execution_readiness(root, plan, require_behavior_checks=True)
    _write(artifacts / "readiness.json", readiness)
    original_tests = _test_hashes(root)
    baseline = capture_capability_baseline(root, plan, allow_execution=True)
    _write(artifacts / "baseline.json", baseline)
    if baseline["verification_status"] != "ready":
        raise RuntimeError("Original observations did not establish a usable frozen baseline")

    # The fixed synthetic writer. The graph rewrite execution demo separately exercises the
    # author/verifier boundary.
    for name in REMOVED:
        (root / name).unlink()
    pi = "pi = 3.14159" if scenario == "behavior-regression" else "from math import pi"
    for name, text in CANDIDATE.items():
        (root / name).write_text(text.format(pi=pi))
    _git(root, "add", "-u")
    _git(root, "commit", "-q", "-m", "Retire rendering, the report command and the native helper"
         + (" and inject a rounded constant" if scenario == "behavior-regression" else ""))
    candidate_commit = _git(root, "rev-parse", "HEAD")
    verified = verify_capability_scope(root, baseline["baseline_path"], allow_execution=True)
    verification_path = _write(artifacts / "verification.json", verified)
    installation_path = artifacts / "installation.json"
    installed = check_installation(
        root, installation_checks(scenario == "installation-failure"),
        output=installation_path, python_executable=sys.executable, allow_execution=True,
    )
    # This offline demonstration deliberately preserves failing scenarios for
    # comparison; it must not launch the default coding agent to repair them.
    report = create_run_report(root, verification_path, installation_path=installation_path,
                               output=artifacts / "run.json", html_output=artifacts / "run.html",
                               auto_repair=False)
    if _test_hashes(root) != original_tests:
        raise RuntimeError("Original tests or frozen delivery scripts changed")
    if _git(root, "rev-parse", "HEAD") != candidate_commit or _git(root, "status", "--porcelain"):
        raise RuntimeError("Evidence generation changed the committed fixture")
    # The retained output comparisons; the checks of what was retired are out of scope and not run.
    comparisons = [item for item in verified["checks"] if item["compare"] == "output" and item["scope"] == "retained"]
    observation = {
        "scenario": scenario, "original_commit": original_commit, "candidate_commit": candidate_commit,
        "status": report["status"], "verification_status": verified["status"],
        "budget_status": verified["budget_status"], "installation_status": installed["status"],
        "actual_size": verified["actual_size"],
        "original_tests_unchanged": True, "selection_round_trip_preserved": True,
        "retained_files": plan["selection"]["retained_files"],
        "understanding": {"provider": block["provider"], "tool": block["tool"], "coverage": block["coverage"],
                          "related_pairs": [[relation["source"], relation["target"]] for relation in block["relations"]]},
        "binding_report": str(artifacts / "binding-report.json"),
        "output_comparisons": [{"name": item["name"], "status": item["status"],
                                "candidate_exit_code": item["current"]["exit_code"],
                                "original_stdout_sha256": item["baseline"]["stdout_sha256"],
                                "candidate_stdout_sha256": item["current"]["stdout_sha256"]}
                               for item in comparisons],
        "installation_steps": [{key: result.get(key) for key in ("name", "status", "exit_code", "reason")}
                               for result in installed["results"]],
        "report": report["report_path"], "html": report["html_path"],
        "verification": str(verification_path), "installation": str(installation_path),
        "readiness": str(artifacts / "readiness.json"),
    }
    expected = {
        "success": ("checks_passed", "passed", "checks_passed"),
        "behavior-regression": ("regressed", "passed", "regressed"),
        "installation-failure": ("checks_passed", "failed", "unverified"),
    }[scenario]
    actual = (verified["status"], installed["status"], report["status"])
    if actual != expected or verified["budget_status"] != "met":
        raise RuntimeError("Unexpected demo outcome: " + json.dumps(observation))
    if scenario == "behavior-regression":
        observation["exit_zero_output_regression_detected"] = any(
            item["status"] == "regressed" and item["candidate_exit_code"] == 0
            and item["original_stdout_sha256"] != item["candidate_stdout_sha256"]
            for item in observation["output_comparisons"])
        if not observation["exit_zero_output_regression_detected"]:
            raise RuntimeError("The frozen output comparator did not detect the exit-zero regression")
    if scenario == "installation-failure":
        observation["missing_wheel_installation_failed"] = (
            installed["results"][1]["status"] == "failed"
            and installed["results"][1]["exit_code"] != 0
            and installed["results"][2]["status"] == "not_run")
        if not observation["missing_wheel_installation_failed"]:
            raise RuntimeError("Missing wheel was not represented as a failed installation")
    _write(artifacts / "demo-observation.json", observation)
    return observation


def run_demo(destination=None, scenarios=SCENARIOS):
    """Create only a fresh workspace; leave its reports available for inspection."""
    if not scenarios or any(scenario not in SCENARIOS for scenario in scenarios):
        raise ValueError("Select at least one known demonstration scenario")
    root = Path(tempfile.mkdtemp(prefix="nanolize-understanding-delivery-")) if destination is None else Path(destination).absolute()
    if destination is not None:
        root.mkdir(parents=True, exist_ok=False)
    observations = {scenario: _scenario(root / scenario, scenario) for scenario in scenarios}
    summary = {"demo_status": "expected_outcomes_observed", "workspace": str(root),
               "recorded_structure_index_fixture": True, "indexer_or_model_executed": False,
               "dependency_downloads": False, "training_or_gpu": False,
               "scenarios": observations}
    _write(root / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New, nonexistent directory for fixture repositories and reports")
    parser.add_argument("--scenario", choices=("all", *SCENARIOS), default="all")
    args = parser.parse_args(argv)
    result = run_demo(args.output, SCENARIOS if args.scenario == "all" else (args.scenario,))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
