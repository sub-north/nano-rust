#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent installed-artifact expectations, executed only inside a fresh venv."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib import import_module, metadata, resources
from pathlib import Path

# Independent acceptance specification. Never derive this from either registry:
# two matching omissions must fail rather than certify one another.
EXPECTED_TOOLS = {
    "inspect_repository", "capture_baseline", "verify_repository", "discover_capabilities",
    "plan_capabilities", "capture_capability_baseline", "verify_capability_scope",
    "share_capability_preview", "capability_preview_status", "stop_capability_preview",
    "audit_check_scope", "check_installation", "create_run_report", "start_execution_review",
    "execution_review_status", "stop_execution_review", "submit_execution_review", "discover_evidence", "inspect_evidence",
    "export_verification_bundle", "verify_verification_bundle", "operation_identity",
    "task_doctor", "execution_job_status", "cancel_execution_job", "resume_execution_job",
    "cleanup_execution_job", "bind_understanding",
    "publish_report_site", "report_publication_status",
    "build_agent_knowledge", "export_agent_knowledge", "query_agent_knowledge",
    "start_run_dashboard", "record_run_progress", "run_dashboard_status", "stop_run_dashboard",
    "propose_test_environment", "prepare_test_environment", "stop_nanolize_processes",
    "design_leaf_tests", "hold_execution_job", "job_state", "job_operation",
    "propose_contract",
    "try_runners",
    "prepare_codegraph", "build_code_index",
    "discover_performance_claims",
    "open_input_branch", "close_input_branch",
}
EXPECTED_ASSETS = {"viewer.html", "viewer.css", "viewer.js", "planner.js", "execution.js",
                   "function-tree.js", "tree-layout.js", "understanding-graph.js", "workflow.json",
                   "report.js", "report.css", "planner-theme.css", "progressive-graph.js", "semantic-zoom.js",
                   "run-dashboard.html", "run-dashboard.css", "run-dashboard.js",
                   "run-graph.js", "run-flow.js", "run-flow.css",
                   "run-overview.html", "run-overview.css", "run-overview.js", "run-progress.js", "run-sky.js",
                   "trajectory.html", "trajectory.css", "trajectory.js", "es_benchmark_runner.js",
                   "theme.css", "theme-assets.css", "theme-fonts-LICENSE.txt", "wordmark.js"}
EXPECTED_RUNNERS = ("claude_author", "claude_controller", "claude_role",
                    "agy_author", "agy_controller", "agy_role",
                    "pi_author", "pi_controller", "pi_role")
EXPECTED_PROMPTS = {
    "author.prompt", "author.prompt.controller_job", "author.contract.instructions", "author.policy.objective",
    "author.policy.advisory", "author.feedback.repair", "author.feedback.metadata", "author.knowledge.retrieval",
    "author.knowledge.overview", "author.knowledge.authoring_policy", "controller.guide", "examiner.prompt",
    "solver.prompt", "judge.prompt", "judge.lightweight", "shared.isolation",
    "test_designer.prompt", "test_reviewer.prompt",
    "review_chat.prompt", "host.mcp_instructions", "author.trial", "controller.trial", "shared.trial",
    "author.prompt.token_count",
}
# The tokenizer's vocabulary in the wheel (nanolize/tokenizer/), by its digest: a size is counted with
# these bytes and with nothing fetched in their place.
EXPECTED_VOCABULARY = {"cl100k_base.tiktoken": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"}
# Run by the installed interpreter: no connection can be made, and it prints what two words count.
OFFLINE_COUNT = """import socket
def refused(*_, **__):
    raise SystemExit("the tokenizer tried to use the network")
socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = refused
from nanolize import code_size
print(code_size._tokenizer().encode_ordinary("hello world"))
"""


def require(condition, description):
    if not condition:
        raise RuntimeError(description)


def cli(*arguments, success=True):
    command = Path(sys.executable).parent / ("nanolize.exe" if os.name == "nt" else "nanolize")
    result = subprocess.run([str(command), *map(str, arguments)], capture_output=True,
                            text=True, timeout=60)
    require((result.returncode == 0) == success,
            "Installed CLI returned an unexpected status: " + " ".join(map(str, arguments[:2])))
    return json.loads(result.stdout) if result.stdout.strip().startswith("{") else result


def offline_count():
    """What the installed tokenizer makes of two words when it can reach no network and tiktoken's
    cache directory is a new, empty one; and whether that directory is still empty afterwards."""
    with tempfile.TemporaryDirectory(prefix="tokenizer-cache-", dir=Path.cwd()) as cache:
        result = subprocess.run([sys.executable, "-I", "-c", OFFLINE_COUNT], capture_output=True, text=True, timeout=120,
                                env={**os.environ, "TIKTOKEN_CACHE_DIR": cache})
        return result.returncode, result.stdout.strip(), os.listdir(cache)


async def protocol(declaration, plugin_root, target, manifest, *, exercise):
    from mcp import Client, StdioServerParameters

    parameters = StdioServerParameters(command=declaration["command"],
        args=[value.replace("${CLAUDE_PLUGIN_ROOT}", str(plugin_root)).replace("${PLUGIN_ROOT}", str(plugin_root))
              for value in declaration["args"]], cwd=Path.cwd(), env=dict(os.environ))
    async with Client(parameters, read_timeout_seconds=45) as client:
        tools = {item.name: item for item in (await client.list_tools()).tools}
        require(set(tools) == EXPECTED_TOOLS, "Packaged plugin MCP tools differ from the independent tool list")
        require(client.server_info.name == "nanolize", "MCP server identity mismatch")
        require(client.server_info.version == metadata.version("nanolize"), "MCP version mismatch")
        require(tools["verify_verification_bundle"].input_schema["properties"]["allow_execution"]["default"] is False,
                "Bundle execution must default to unauthorized")
        for name in ("plan_capabilities", "bind_understanding", "start_execution_review"):
            require("mode" not in tools[name].input_schema["properties"],
                    "Unified workflow must not expose a mode picker: " + name)

        async def call(name, arguments, error=False):
            result = await client.call_tool(name, arguments)
            require(bool(result.is_error) == error, name + " returned an unexpected protocol error")
            return result.structured_content

        discovered = await call("discover_evidence", {"path": str(target), "manifest": manifest})
        require(discovered["summary"]["complete"], "Installed discovery is incomplete")
        require(not (target / "optional.imported").exists(), "Static discovery executed target code")
        await call("discover_evidence", {"path": str(target), "scope": ".."}, error=True)
        focused = await call("inspect_evidence", {"path": str(target),
            "evidence_id": discovered["evidence_id"], "section": "symbol", "capability": "core"})
        require(focused["total"] >= 1 and focused["verification_status"] == "unverified",
                "Focused static facts must not claim verification")
        manifest_path = target.parent / "manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        # Scope is independent of the code budget. Keep these expectations
        # explicit so matching CLI/MCP regressions cannot certify each other.
        scope_cases = (
            ("default core", {}, [], ["core"], ["optional"]),
            ("explicit core", {"scope_preset": "core"}, ["--scope", "core"], ["core"], ["optional"]),
            ("all features", {"scope_preset": "all"}, ["--scope", "all"], ["core", "optional"], []),
            ("add optional", {"locked": ["optional"]}, ["--lock", "optional"], ["core", "optional"], []),
            ("edit all features", {"scope_preset": "all", "excluded": ["optional"]},
             ["--scope", "all", "--exclude", "optional"], ["core"], ["optional"]),
        )
        for label, options, arguments, kept, removed in scope_cases:
            rewrite = await call("plan_capabilities", {"path": str(target), "manifest": manifest,
                                                       "retain_percent": 50, **options})
            rewrite_cli = cli("plan", target, "--capabilities", manifest_path,
                              "--retain", "50", *arguments, "--json")
            for surface, result in (("MCP", rewrite), ("CLI", rewrite_cli)):
                require(result["mode"] == "rewrite" and result["selection"]["kept"] == kept
                        and result["selection"]["removed"] == removed
                        and result["source_budget"]["target_percent"] == 50,
                        "Installed " + surface + " rewrite scope mismatch: " + label)
        await call("plan_capabilities", {"path": str(target), "manifest": manifest,
                                        "excluded": ["core"]}, error=True)
        cli("plan", target, "--capabilities", manifest_path, "--exclude", "core", "--json", success=False)
        if not exercise:
            return sorted(tools)
        plan = await call("plan_capabilities", {"path": str(target), "manifest": manifest, "retain_percent": 50, "excluded": ["optional"]})
        frozen = await call("capture_capability_baseline", {"path": str(target), "plan": plan,
                                                            "allow_execution": True})
        bundle = await call("export_verification_bundle", {"path": str(target),
            "baseline_path": frozen["baseline_path"], "output": str(target.parent / "bundle.json")})
        bundle_file_sha = hashlib.sha256(Path(bundle["bundle_path"]).read_bytes()).hexdigest()
        candidate = target.parent / "candidate"
        shutil.copytree(target, candidate, ignore=shutil.ignore_patterns(".nanolize", "__pycache__"))
        (candidate / "optional.py").unlink()
        arguments = {"path": str(candidate), "bundle_path": bundle["bundle_path"],
                     "expected_sha256": bundle["bundle_sha256"], "allow_execution": True}
        good = await call("verify_verification_bundle", arguments)
        require(good["status"] == "checks_passed" and good["budget_status"] == "met",
                "Installed bundle rejected a correct retained candidate")
        command = ("verify-bundle", candidate, "--bundle", bundle["bundle_path"],
                   "--expected-sha256", bundle["bundle_sha256"], "--allow-execution", "--json")
        require(cli(*command)["status"] == "checks_passed", "CLI bundle positive case failed")
        cli("verify-bundle", candidate, "--bundle", bundle["bundle_path"],
            "--expected-sha256", bundle["bundle_sha256"], "--json", success=False)
        (candidate / "core.py").write_text("def value():\n    return 99\n")
        bad = await call("verify_verification_bundle", arguments)
        require(bad["status"] == "regressed" and bad["checks"][0]["current"]["exit_code"] == 0,
                "Wrong output with exit zero escaped installed bundle comparison")
        require(cli(*command, success=False)["status"] == "regressed", "CLI did not reject wrong output")
        require(hashlib.sha256(Path(bundle["bundle_path"]).read_bytes()).hexdigest() == bundle_file_sha,
                "Verification modified the frozen bundle")
        return sorted(tools)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    import nanolize

    require(sys.prefix != sys.base_prefix, "Acceptance requires a fresh virtual environment")
    require(Path(nanolize.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
            "Harness imports came from a checkout or another environment")
    require("PYTHONPATH" not in os.environ, "Acceptance must not inject checkout PYTHONPATH")
    version = metadata.version("nanolize")
    plugin = Path(args.plugin_root)
    for reference in ("docs/reliable-workflows.md", "docs/capability-planner.png",
                      "scripts/verify_codegraph_integration.py",
                      "docs/structure-index.md", "docs/graph-rewrite.md", "docs/post-nanolize-reports.md",
                      "examples/run_understanding_demo.py",
                      "examples/run_understanding_delivery_demo.py",
                      "examples/run_graph_rewrite_demo.py",
                      "examples/structure_index/sample.py",
                      "examples/structure_index/index.jsonl",
                      "examples/structure_index/capabilities.json",
                      "examples/structure_index/delivery/snapshot.py",
                      "examples/structure_index/project/shapes/__init__.py",
                      "skills/simplify-code/references/structure-index.md",
                      "skills/simplify-code/references/graph-rewrite.md",
                      "examples/execution_portal/README.md",
                      "examples/execution_portal/worker.mjs",
                      "examples/capability_project/capabilities.json"):
        require((plugin / reference).is_file(), "Packaged skill reference is missing: " + reference)
    antigravity = json.loads((plugin / ".antigravity-plugin/plugin.json").read_text())
    codex = json.loads((plugin / ".codex-plugin/plugin.json").read_text())
    claude = json.loads((plugin / ".claude-plugin/plugin.json").read_text())
    pi = json.loads((plugin / "package.json").read_text())  # what makes the plugin a Pi package
    require(antigravity["name"] == codex["name"] == claude["name"] == pi["name"] == "nanolize",
            "Packaged plugin names differ from the installed command")
    require(antigravity["version"] == codex["version"] == claude["version"] == pi["version"]
            == nanolize.__version__ == version,
            "Installed wheel and plugin versions differ")
    declared = pi.get("pi") if isinstance(pi.get("pi"), dict) else {}
    require(declared.get("skills") == ["./skills"] and (plugin / "skills").is_dir()
            and declared.get("extensions") == ["./.pi/extensions/nanolize.ts"]
            and (plugin / ".pi/extensions/nanolize.ts").is_file(),
            "Packaged Pi package does not declare the plugin's skills and its extension")
    for name in EXPECTED_ASSETS:
        require(resources.files("nanolize").joinpath("assets", name).is_file(), "Wheel is missing asset: " + name)
    for name in EXPECTED_RUNNERS:  # the adapters a job names as python -m nanolize.runners.<name>
        require(resources.files("nanolize").joinpath("runners", name + ".py").is_file()
                and callable(getattr(import_module("nanolize.runners." + name), "main", None)),
                "Wheel is missing the runner adapter: " + name)
    for name, sha256 in EXPECTED_VOCABULARY.items():
        vocabulary = resources.files("nanolize").joinpath("tokenizer", name)
        require(vocabulary.is_file() and hashlib.sha256(vocabulary.read_bytes()).hexdigest() == sha256,
                "Wheel is missing the tokenizer vocabulary, or holds other bytes: " + name)
    require(offline_count() == (0, "[15339, 1917]", []),
            "Installed tokenizer did not count with no network and an empty cache directory")
    from nanolize import prompts
    for name in EXPECTED_PROMPTS:
        require(bool(prompts.text(name)), "Wheel is missing prompt text: " + name)
    require("modify, execute" in prompts.render("examiner.prompt", count="2", task_types="modify, execute"),
            "Installed examiner prompt did not render")
    require(prompts.policy()["schema_version"] == 1, "Installed rewrite policy is invalid")
    require(prompts.problems() == [], "Installed prompt catalog has problems: " + "; ".join(prompts.problems()))
    listed = cli("prompts", "list", "--json")
    require({item["id"] for item in listed["entries"]} >= EXPECTED_PROMPTS, "CLI does not list the installed prompt catalog")
    identity = cli("identity", "--catalog", "--json")
    require(identity["operation_count"] == len(EXPECTED_TOOLS) and
            {item["name"] for item in identity["catalog"]} == EXPECTED_TOOLS,
            "CLI operation catalog differs from independent expectation")
    require(identity["compatibility"] == "unknown", "Missing expected contract must stay unknown")
    mismatch = cli("identity", "--expected-digest", "0" * 64, "--json", success=False)
    require(mismatch["compatibility"] == "mismatch", "Mismatched contract was silently accepted")
    with tempfile.TemporaryDirectory(prefix="count-", dir=Path.cwd()) as directory:
        Path(directory, "words.txt").write_text("hello world")
        Path(directory, "core.py").write_text("def run(value):\n    return value * 2\n")
        counted = cli("count-tokens", directory, "--json")
        require((counted["total_tokens"], counted["source_tokens"], counted["configuration_tokens"], counted["complete"])
                == (13, 11, 2, True), "Installed CLI did not count a directory's tokens")
    with tempfile.TemporaryDirectory(prefix="fixture-", dir=Path.cwd()) as temporary:
        target = Path(temporary) / "original"
        target.mkdir()
        (target / "core.py").write_text("def value():\n    return 7\n")
        (target / "optional.py").write_text("# optional\n" * 60 +
            "from pathlib import Path\nPath('optional.imported').touch()\n")
        (target / "tests").mkdir()
        (target / "tests/oracle.txt").write_text("Fixed synthetic input\n")
        manifest = {"schema_version": 1, "name": "Distribution probe", "goal": "Keep core output",
            "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
                             {"id": "optional", "label": "Optional", "paths": ["optional.py"]}],
            "checks": [{"name": "output", "argv": [sys.executable, "-B", "-c", "import core; print(core.value())"],
                        "compare": "output", "inputs": ["tests/oracle.txt"], "capabilities": ["core"],
                        "runtime": {"python": True, "modules": ["core"]}}]}
        require(cli("discover-evidence", target, "--json")["summary"]["complete"], "CLI discovery failed")
        cli("discover-evidence", target, "--scope", "..", "--json", success=False)
        require(not (target / "optional.imported").exists(), "CLI discovery executed a target import")
        codex_command = json.loads((plugin / ".codex-plugin/mcp.json").read_text())["mcpServers"]["nanolize"]
        observed = asyncio.run(protocol(codex_command, plugin, target, manifest, exercise=True))
        asyncio.run(protocol(claude["mcpServers"]["nanolize"], plugin, target, manifest, exercise=False))
        agy_command = json.loads((plugin / "mcp_config.json").read_text())["mcpServers"]["nanolize"]
        asyncio.run(protocol(agy_command, plugin, target, manifest, exercise=False))
    result = {"status": "passed", "installed_version": version, "python_version": sys.version.split()[0],
              "isolation": "fresh venv, unrelated cwd, no PYTHONPATH, installed wheel imports",
              "expected_tool_count": len(EXPECTED_TOOLS), "observed_tools": observed,
              "checks": ["wheel assets", "wheel tokenizer vocabulary by digest, counting with no network and no cache",
                         "wheel stage prompts and rendering", "plugin version parity", "CLI independent tool catalog",
                         "CLI token count of a directory",
                         "CLI unknown/mismatched operation contract", "CLI static discovery positive/negative",
                         "Codex packaged MCP command", "Claude packaged MCP launcher",
                         "MCP independent tool catalog", "MCP focused discovery positive/negative",
                         "CLI/MCP unified rewrite: default core, explicit core/all and editable scope",
                         "CLI/MCP required core exclusion rejected",
                         "frozen bundle MCP/CLI positive", "unauthorized bundle execution rejected",
                         "exit-zero wrong-output MCP/CLI negative", "frozen bundle bytes unchanged"],
              "dependencies": {item.metadata["Name"]: item.version for item in metadata.distributions()
                               if item.metadata["Name"]}}
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
