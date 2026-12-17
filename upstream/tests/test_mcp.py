# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shipped MCP server through a real stdio subprocess."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from nanolize import __version__

try:
    from mcp import Client, StdioServerParameters
except ImportError:
    Client = None
    StdioServerParameters = None


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = """def allowed(name):
    if name is None:
        return False
    if name == "":
        return False
    if name == "root":
        return False
    if name == "admin":
        return False
    return True
"""
SIMPLIFIED = """def allowed(name):
    return name not in (None, "", "root", "admin")
"""
CHECK = """from pathlib import Path
from access import allowed
for name, expected in [(None, False), ("", False), ("root", False),
                       ("admin", False), ("member", True), ("Alice", True)]:
    assert allowed(name) is expected, (name, expected)
Path("check.ran").write_text("executed")
print("original behavior checks passed")
"""


@unittest.skipIf(Client is None, "Install nanolize's MCP dependency to run protocol tests")
class MCPIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix="nanolize-mcp-")
        self.addCleanup(self.temporary.cleanup)
        self.project = Path(self.temporary.name)
        (self.project / "access.py").write_text(ORIGINAL)
        (self.project / "check.py").write_text(CHECK)
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            part for part in [str(ROOT / "src"), environment.get("PYTHONPATH", "")] if part
        )
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        self.parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "nanolize.mcp_server"],
            env=environment,
            cwd=self.project,
        )

    async def test_discovers_exact_tools_and_honest_execution_annotations(self):
        async with Client(self.parameters, read_timeout_seconds=15) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            self.assertEqual(
                set(tools),
                {
                    "inspect_repository",
                    "capture_baseline",
                    "verify_repository",
                    "discover_capabilities",
                    "bind_understanding",
                    "build_agent_knowledge",
                    "export_agent_knowledge",
                    "query_agent_knowledge",
                    "plan_capabilities",
                    "propose_contract",
                    "capture_capability_baseline",
                    "verify_capability_scope",
                    "share_capability_preview",
                    "capability_preview_status",
                    "stop_capability_preview",
                    "audit_check_scope",
                    "check_installation",
                    "create_run_report",
                    "publish_report_site",
                    "report_publication_status",
                    "start_execution_review",
                    "execution_review_status",
                    "stop_execution_review",
                    "submit_execution_review",
                    "operation_identity",
                    "discover_evidence",
                    "inspect_evidence",
                    "export_verification_bundle",
                    "verify_verification_bundle",
                    "task_doctor",
                    "try_runners",
                    "execution_job_status",
                    "cancel_execution_job",
                    "resume_execution_job",
                    "cleanup_execution_job",
                    "hold_execution_job",
                    "job_state",
                    "job_operation",
                    "start_run_dashboard",
                    "record_run_progress",
                    "run_dashboard_status",
                    "stop_run_dashboard",
                    "propose_test_environment",
                    "prepare_test_environment",
                    "prepare_codegraph",
                    "build_code_index",
                    "stop_nanolize_processes",
                    "design_leaf_tests",
                    "discover_performance_claims",
                    "open_input_branch",
                    "close_input_branch",
                },
            )
            # Leaf test design runs owner runners and checks; it defaults to no execution. (No tool writes
            # test facts any more: write_test_facts went with the facts.)
            for name in ("design_leaf_tests",):
                self.assertTrue(tools[name].annotations.destructive_hint, name)
                self.assertIs(tools[name].input_schema["properties"]["allow_execution"]["default"], False)
            self.assertIn("check_validation", tools["capture_capability_baseline"].input_schema["properties"])
            self.assertTrue(tools["propose_test_environment"].annotations.read_only_hint)
            self.assertIs(tools["prepare_test_environment"].input_schema["properties"]["allow_execution"]["default"], False)
            self.assertTrue(tools["prepare_test_environment"].annotations.open_world_hint)
            # The installation runs in the background: a call waits a short time by default, and the same tool
            # adds to an environment and says how far one is. An index is a parameter, never a pip option.
            prepare = tools["prepare_test_environment"].input_schema
            self.assertEqual({name: prepare["properties"][name].get("default")
                              for name in ("timeout", "mode", "wait", "index_url", "extra_index_urls", "requirements")},
                             {"timeout": 3600, "mode": "create", "wait": 30, "index_url": None, "extra_index_urls": None,
                              "requirements": None})
            self.assertEqual(prepare["required"], ["path", "output_dir"])
            # Installing the pinned codegraph may use the network: authorized like the test environment. It
            # takes no version, no address, no archive and no directory from its caller: a mirror and a
            # downloaded archive are settings of the machine's owner.
            codegraph = tools["prepare_codegraph"]
            self.assertEqual(sorted(codegraph.input_schema["properties"]), ["allow_execution", "timeout"])
            self.assertIs(codegraph.input_schema["properties"]["allow_execution"]["default"], False)
            self.assertNotIn("required", codegraph.input_schema)
            # The index is built by one call that names the checkout and the run's state, and nothing of the tool.
            index = tools["build_code_index"]
            self.assertEqual(sorted(index.input_schema["properties"]), ["allow_execution", "path", "state_root", "timeout"])
            self.assertIs(index.input_schema["properties"]["allow_execution"]["default"], False)
            self.assertEqual(sorted(index.input_schema["required"]), ["path", "state_root"])
            for tool in (codegraph, index):
                self.assertEqual((tool.annotations.read_only_hint, tool.annotations.destructive_hint,
                                  tool.annotations.idempotent_hint, tool.annotations.open_world_hint),
                                 (False, False, True, True))
                for word in ("codegraph install", "codegraph init", "npx", "npm install"):
                    self.assertNotIn(word, tool.description)
            # The run page observes jobs; none of its tools runs checks or a runner.
            for name in ("start_run_dashboard", "record_run_progress", "run_dashboard_status", "stop_run_dashboard"):
                self.assertFalse(tools[name].annotations.destructive_hint, name)
                self.assertNotIn("allow_execution", tools[name].input_schema["properties"], name)
            self.assertTrue(tools["inspect_repository"].annotations.read_only_hint)
            # With output it writes the whole discovery to one new file: no longer read-only, never destructive.
            self.assertFalse(tools["discover_capabilities"].annotations.read_only_hint)
            self.assertFalse(tools["discover_capabilities"].annotations.destructive_hint)
            self.assertIn("output", tools["discover_capabilities"].input_schema["properties"])
            self.assertTrue(tools["audit_check_scope"].annotations.read_only_hint)
            self.assertFalse(tools["check_installation"].annotations.read_only_hint)
            self.assertTrue(tools["check_installation"].annotations.open_world_hint)
            self.assertTrue(tools["create_run_report"].annotations.open_world_hint)
            self.assertIs(tools["check_installation"].input_schema["properties"]["allow_execution"]["default"], False)
            self.assertFalse(tools["plan_capabilities"].annotations.destructive_hint)
            # The conversion reads source and writes one new manifest, and beside the original test files the
            # tests it recovered from a left-out check: it runs nothing and asks for no authorization.
            convert = tools["propose_contract"]
            self.assertEqual((convert.annotations.read_only_hint, convert.annotations.destructive_hint,
                              convert.annotations.open_world_hint), (False, False, False))
            self.assertEqual(sorted(convert.input_schema["required"]), ["manifest_path", "output_path", "path"])
            self.assertIs(convert.input_schema["properties"]["keep_checks"]["default"], False)
            self.assertIs(convert.input_schema["properties"]["recover"]["default"], True)
            self.assertNotIn("allow_execution", convert.input_schema["properties"])
            self.assertTrue(tools["share_capability_preview"].annotations.open_world_hint)
            self.assertFalse(tools["share_capability_preview"].annotations.read_only_hint)
            self.assertTrue(tools["capability_preview_status"].annotations.read_only_hint)
            self.assertFalse(tools["start_execution_review"].annotations.read_only_hint)
            self.assertTrue(tools["start_execution_review"].annotations.destructive_hint)
            self.assertTrue(tools["start_execution_review"].annotations.open_world_hint)
            self.assertTrue(tools["execution_review_status"].annotations.read_only_hint)
            execution_fields = tools["start_execution_review"].input_schema["properties"]
            self.assertIs(execution_fields["allow_execution"]["default"], False)
            self.assertNotIn("require_behavior_checks", execution_fields)  # the audit is always on
            # A job started here tries its runners first; the trial itself launches the owner's runners.
            self.assertIs(execution_fields["runner_trial"]["default"], True)
            self.assertTrue(tools["try_runners"].annotations.destructive_hint)
            self.assertIs(tools["try_runners"].input_schema["properties"]["allow_execution"]["default"], False)
            self.assertNotIn("analysis_config", tools["discover_evidence"].input_schema["properties"])
            stop = tools["stop_nanolize_processes"]
            self.assertTrue(stop.annotations.destructive_hint)
            self.assertEqual({name: field["default"] for name, field in stop.input_schema["properties"].items()},
                             {"dry_run": False, "include_current": False})
            self.assertIsNone(execution_fields["max_attempts"]["default"])
            self.assertEqual({choice["type"] for choice in execution_fields["max_attempts"]["anyOf"]},
                             {"integer", "null"})
            self.assertIn("installation_checks", execution_fields)
            self.assertIn("installation_python", execution_fields)
            self.assertNotIn("auth_token", execution_fields)
            self.assertNotIn("api_only", execution_fields)
            for name in [
                "capture_baseline",
                "verify_repository",
                "capture_capability_baseline",
                "verify_capability_scope",
                "verify_verification_bundle",
                "cancel_execution_job",
                "resume_execution_job",
                "cleanup_execution_job",
                "submit_execution_review",
            ]:
                tool = tools[name]
                self.assertFalse(tool.annotations.read_only_hint)
                self.assertTrue(tool.annotations.destructive_hint)
                self.assertTrue(tool.annotations.open_world_hint)
                self.assertIs(tool.input_schema["properties"]["allow_execution"]["default"], False)
            result = await client.call_tool(
                "inspect_repository",
                {"path": str(self.project)},
            )
            self.assertFalse(result.is_error, result.content)
            self.assertIsInstance(result.structured_content, dict)
            self.assertFalse((self.project / "check.ran").exists())

    async def test_the_codegraph_tools_need_authorization_and_what_cannot_be_made_is_no_tool_error(self):
        from nanolize import codegraph_tool
        cache, state = self.project / "cache", Path(self.enterContext(TemporaryDirectory(prefix="nanolize-mcp-state-")))
        archive = Path(self.enterContext(TemporaryDirectory(prefix="nanolize-mcp-archive-"))) / "not-the-pinned.tgz"
        archive.write_bytes(b"an archive somebody copied here; not the pinned one")
        # The owner's setting, in the server's environment: no call below reaches for the network.
        parameters = StdioServerParameters(command=sys.executable, args=["-m", "nanolize.mcp_server"], cwd=self.project,
                                           env={**self.parameters.env, "XDG_CACHE_HOME": str(cache),
                                                codegraph_tool.ARCHIVE_VARIABLE: str(archive)})
        async with Client(parameters, read_timeout_seconds=60) as client:
            for name, arguments in (("prepare_codegraph", {}),
                                    ("build_code_index", {"path": str(self.project), "state_root": str(state)})):
                blocked = await client.call_tool(name, arguments)
                self.assertTrue(blocked.is_error, blocked.content)
                self.assertIn("allow_execution=True", blocked.content[0].text)
            refused = await client.call_tool("prepare_codegraph", {"allow_execution": True, "timeout": 0})
            self.assertTrue(refused.is_error, refused.content)
            self.assertFalse(cache.exists())
            # What cannot be installed is an answer, so a run goes on without the structure index.
            failed = await client.call_tool("prepare_codegraph", {"allow_execution": True})
            self.assertFalse(failed.is_error, failed.content)
            self.assertEqual((failed.structured_content["status"], failed.structured_content["reason"]),
                             ("unavailable", "integrity_mismatch"))
            self.assertEqual([path.name for path in (cache / "nanolize" / "tools").iterdir()], ["codegraph.lock"])
            # And so is an index that cannot be built: here of a directory that is no Git checkout.
            failed = await client.call_tool("build_code_index", {
                "path": str(self.project), "state_root": str(state), "allow_execution": True})
            self.assertFalse(failed.is_error, failed.content)
            self.assertEqual(failed.structured_content["status"], "unavailable")
            self.assertIn(failed.structured_content["reason"], ("source_not_clean", "integrity_mismatch"))
            self.assertEqual(list(state.rglob("*.db")), [])

    async def test_run_page_language_reaches_the_served_page(self):
        from urllib.request import urlopen
        state = Path(self.enterContext(TemporaryDirectory(prefix="nanolize-mcp-state-")))
        async with Client(self.parameters, read_timeout_seconds=60) as client:
            refused = await client.call_tool("start_run_dashboard", {
                "path": str(self.project), "state_root": str(state), "language": "fr"})
            self.assertTrue(refused.is_error)
            self.assertFalse((state / "runs").exists() and any((state / "runs").iterdir()))
            started = await client.call_tool("start_run_dashboard", {
                "path": str(self.project), "state_root": str(state), "language": "zh-CN"})
            self.assertFalse(started.is_error, started.content)
            receipt = started.structured_content
            try:
                self.assertEqual((receipt["status"], receipt["language"]), ("ready", "zh-CN"))
                with urlopen(receipt["url"], timeout=10) as response:  # the link, with the page's key
                    self.assertIn('<html lang="zh-CN">', response.read().decode())
                self.assertRegex(receipt["url"], r"\Ahttp://127\.0\.0\.1:[0-9]+/\?key=[A-Za-z0-9_-]+\Z")
                status = await client.call_tool("run_dashboard_status", {
                    "state_root": str(state), "run_id": receipt["run_id"]})
                self.assertEqual(status.structured_content["language"], "zh-CN")
                # Recording a step answers with what was recorded, not with the whole record and its history.
                for number in range(3):
                    recorded = await client.call_tool("record_run_progress", {
                        "state_root": str(state), "run_id": receipt["run_id"], "stage": "discover", "status": "active",
                        "summary": "step %d" % number, "steps": [{"id": "env", "label": "Environment", "status": "done"}]})
                    self.assertFalse(recorded.is_error, recorded.content)
                self.assertEqual(recorded.structured_content, {
                    "schema_version": 1, "run_id": receipt["run_id"], "stage": "discover", "status": "active",
                    "steps": [{"id": "env", "label": "Environment", "status": "done"}]})
                record = json.loads((state / "runs" / receipt["run_id"] / "run.json").read_text())
                self.assertEqual([event["message"] for event in record["events"]][-3:], ["step 0", "step 1", "step 2"])
            finally:
                stopped = await client.call_tool("stop_run_dashboard", {
                    "state_root": str(state), "run_id": receipt["run_id"]})
            self.assertEqual(stopped.structured_content["status"], "stopped")

    async def test_execution_review_tools_require_authorization_and_report_missing_service(self):
        state = self.project / "never-created-review-state"
        async with Client(self.parameters, read_timeout_seconds=15) as client:
            await client.list_tools()
            blocked = await client.call_tool("start_execution_review", {
                "path": str(self.project), "manifest_path": str(self.project / "missing.json"),
                "state_root": str(state),
            })
            self.assertTrue(blocked.is_error, blocked.content)
            self.assertIn("allow_execution=True", blocked.content[0].text)
            self.assertFalse(state.exists())
            # A parameter the tool does not have is refused over the session, by name and with the ones the tool
            # has, before the tool says anything of its own (the protocol library alone would drop it and run the tool).
            for name, given in (("start_execution_review", {"path": str(self.project), "state_root": str(state),
                                                            "manifest_path": str(self.project / "missing.json")}),
                                ("try_runners", {})):
                unknown = await client.call_tool(name, {**given, "task_effort": {"enabled": False}})
                self.assertTrue(unknown.is_error, unknown.content)
                self.assertIn(name + ": unknown parameter task_effort (parameters: ", unknown.content[0].text)
                self.assertIn("install the plugin again", unknown.content[0].text)
                self.assertNotIn("allow_execution=True", unknown.content[0].text)
            self.assertFalse(state.exists())
            missing = await client.call_tool("execution_review_status", {
                "state_root": str(state), "review_id": "f" * 32,
            })
            self.assertTrue(missing.is_error, missing.content)
            self.assertIn("FileNotFoundError", missing.content[0].text)
            self.assertFalse(state.exists())

    async def test_propose_contract_writes_a_new_manifest_without_running_the_project(self):
        manifest = {"schema_version": 1, "name": "Access control", "goal": "Preserve the access contract",
                    "capabilities": [{"id": "core", "label": "Allow members", "required": True, "paths": ["access.py"]}],
                    "checks": [{"name": "access", "argv": [sys.executable, "-B", "check.py"], "capabilities": ["core"]}]}
        source, target = self.project / "manifest.json", self.project / "graph-manifest.json"
        source.write_text(json.dumps(manifest))
        arguments = {"path": str(self.project), "manifest_path": str(source), "output_path": str(target)}
        async with Client(self.parameters, read_timeout_seconds=30) as client:
            written = await client.call_tool("propose_contract", arguments)
            self.assertFalse(written.is_error, written.content)
            report = written.structured_content
            self.assertEqual((report["operation"], report["status"], report["manifest_path"]),
                             ("graph_contract_proposal", "written", str(target)))
            proposed = json.loads(target.read_text())
            self.assertEqual([{"surface", "interface"} <= set(node) for node in proposed["capabilities"]], [True])
            self.assertEqual(report["external_capabilities"] + report["internal_capabilities"], 1)
            self.assertEqual(report["interface_entries"], len(proposed["capabilities"][0]["interface"]))
            again = await client.call_tool("propose_contract", {**arguments, "keep_checks": True})
            self.assertTrue(again.is_error)
            self.assertIn("FileExistsError", again.content[0].text)
            # The user's entry option carry=: a list of "auto" and paths. The files go into the manifest's carry,
            # the capability that is wholly kept is declared with why, and a path that matches nothing is
            # refused before anything is written. The candidates are in every report, asked for or not.
            self.assertEqual(report["carry_candidates"], [])
            kept = self.project / "kept-manifest.json"
            listed = await client.call_tool("propose_contract", {**arguments, "output_path": str(kept),
                                                                 "carry": ["auto", "access.py"], "inputs": ["setup.py"]})
            self.assertFalse(listed.is_error, listed.content)
            carried = listed.structured_content["carried"]
            self.assertEqual(([item["path"] for item in carried["files"]], list(carried["by_reason"])),
                             (["access.py"], ["owner_choice"]))
            written_kept = json.loads(kept.read_text())
            self.assertEqual((written_kept["carry"], written_kept["carried_capabilities"]),
                             (["access.py"], [{"capability": "core", "reason": "owner_choice", "note": "carry=access.py"}]))
            wrong = await client.call_tool("propose_contract", {**arguments, "output_path": str(self.project / "wrong.json"),
                                                                "carry": ["acces.py"]})
            self.assertTrue(wrong.is_error)
            self.assertIn("matches no file of the original that can be carried: acces.py", wrong.content[0].text)
            self.assertFalse((self.project / "wrong.json").exists())
            # Review finding 18: one word is a list of one, and the words of a switch are refused in nanolize's
            # words. Before, the tool's types read "off" as false ("carry no data table") and refused "auto".
            word = await client.call_tool("propose_contract", {**arguments, "output_path": str(self.project / "word.json"),
                                                               "carry": "access.py", "inputs": [["setup.py"], ["ext"]]})
            self.assertFalse(word.is_error, word.content)
            self.assertEqual(json.loads((self.project / "word.json").read_text())["carry"], ["access.py"])
            for value in ("off", "on", ""):
                switch = await client.call_tool("propose_contract", {
                    **arguments, "output_path": str(self.project / "switch.json"), "carry": value})
                self.assertTrue(switch.is_error, value)
                self.assertIn("is true or false (whether pure data tables are carried) or a list of", switch.content[0].text)
            self.assertFalse((self.project / "switch.json").exists())
            # False still only switches the carrying of pure data tables off.
            plain = await client.call_tool("propose_contract", {**arguments, "output_path": str(self.project / "plain.json"),
                                                                "carry": False})
            self.assertFalse(plain.is_error, plain.content)
        self.assertEqual(json.loads(target.read_text()), proposed)
        self.assertEqual(json.loads(source.read_text()), manifest)
        self.assertFalse((self.project / "check.ran").exists())

    async def test_baseline_and_verify_preserve_original_checks_and_find_regression(self):
        checks = [
            {
                "name": "behavior",
                "argv": [sys.executable, "-B", "check.py"],
                "compare": "output",
                "timeout": 10,
            }
        ]
        async with Client(self.parameters, read_timeout_seconds=20) as client:
            await client.list_tools()
            blocked = await client.call_tool(
                "capture_baseline",
                {
                    "path": str(self.project),
                    "checks": checks,
                    "output": str(self.project / "blocked.json"),
                },
            )
            self.assertTrue(blocked.is_error, blocked.content)
            self.assertIn("allow_execution=True", blocked.content[0].text)
            self.assertFalse((self.project / "check.ran").exists())

            captured = await client.call_tool(
                "capture_baseline",
                {
                    "path": str(self.project),
                    "checks": checks,
                    "output": str(self.project / "baseline.json"),
                    "allow_execution": True,
                },
            )
            self.assertFalse(captured.is_error, captured.content)
            self.assertTrue((self.project / "check.ran").is_file())
            baseline_path = captured.structured_content["baseline_path"]
            baseline = Path(baseline_path).read_bytes()
            (self.project / "access.py").write_text(SIMPLIFIED)
            verified = await client.call_tool(
                "verify_repository",
                {
                    "path": str(self.project),
                    "baseline_path": baseline_path,
                    "allow_execution": True,
                },
            )
            self.assertFalse(verified.is_error, verified.content)
            self.assertEqual(verified.structured_content["status"], "checks_passed")
            self.assertEqual(Path(baseline_path).read_bytes(), baseline)

            (self.project / "access.py").write_text("def allowed(name):\n    return True\n")
            regressed = await client.call_tool(
                "verify_repository",
                {
                    "path": str(self.project),
                    "baseline_path": baseline_path,
                    "allow_execution": True,
                },
            )
            self.assertFalse(regressed.is_error, regressed.content)
            self.assertEqual(regressed.structured_content["status"], "regressed")
            self.assertEqual(Path(baseline_path).read_bytes(), baseline)

    async def test_both_declared_plugin_commands_connect_from_another_directory(self):
        # Exercise actual installed console scripts, not PYTHONPATH injection.
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        environment["PATH"] = (
            str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", "")
        )
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        # plugin-serve pins itself to a copy of the package; keep that copy out of the user's cache.
        environment["XDG_CACHE_HOME"] = self.enterContext(TemporaryDirectory(prefix="nanolize-mcp-cache-"))
        environment.pop("NANOLIZE_RUNTIME", None)
        claude = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())
        claude_command = claude["mcpServers"]["nanolize"]
        codex_command = json.loads((ROOT / ".codex-plugin" / "mcp.json").read_text())["mcpServers"][
            "nanolize"
        ]
        for name, declaration in [("claude", claude_command), ("codex", codex_command)]:
            with self.subTest(client=name):
                parameters = StdioServerParameters(
                    command=declaration["command"],
                    args=[
                        arg.replace("${CLAUDE_PLUGIN_ROOT}", str(ROOT))
                        for arg in declaration["args"]
                    ],
                    cwd=self.project,
                    env=environment,
                )
                async with Client(parameters, read_timeout_seconds=15) as client:
                    self.assertEqual(client.server_info.version, __version__)
                    self.assertEqual(client.server_info.name, "nanolize")
                    # The installed package may lag this checkout; the exact catalog is checked above.
                    identity = await client.call_tool("operation_identity", {})
                    self.assertEqual(len((await client.list_tools()).tools),
                                     identity.structured_content["operation_count"])
                    result = await client.call_tool(
                        "inspect_repository", {"path": str(self.project)}
                    )
                    self.assertFalse(result.is_error, result.content)
                    self.assertIsInstance(result.structured_content, dict)

    async def test_a_manifest_and_a_plan_too_large_to_pass_are_given_and_answered_as_files(self):
        manifest = {"schema_version": 1, "name": "Access control", "goal": "Preserve the access contract",
                    "capabilities": [{"id": "core", "label": "Allow members", "required": True, "paths": ["access.py"],
                                      "evidence": ["A long note of the owner's on this capability. " * 120]}],
                    "checks": [{"name": "access", "argv": [sys.executable, "-B", "check.py"], "inputs": ["check.py"],
                                "capabilities": ["core"], "compare": "output", "timeout": 10}]}
        notes = Path(self.enterContext(TemporaryDirectory(prefix="nanolize-mcp-notes-")))
        (notes / "manifest.json").write_text(json.dumps(manifest))
        arguments = {"path": str(self.project), "manifest_path": str(notes / "manifest.json")}
        async with Client(self.parameters, read_timeout_seconds=30) as client:
            whole = await client.call_tool("plan_capabilities", arguments)
            self.assertFalse(whole.is_error, whole.content)
            planned = await client.call_tool("plan_capabilities", {**arguments, "plan_output": str(notes / "plan.json")})
            self.assertFalse(planned.is_error, planned.content)
            answer = planned.structured_content
            # The file holds the plan the tool otherwise returns; the answer keeps what says how it went.
            self.assertEqual(json.loads((notes / "plan.json").read_text()),
                             {key: value for key, value in whole.structured_content.items()
                              if key not in {"notice", "scope_check"}})
            # The scope check's report is no file beside the plan: the directory of a plan file is one a job's
            # sessions can read. Without a state directory it is written nowhere; the answer carries the receipt
            # that a plan which goes to no file gets, and the receipt says that there is no file.
            from nanolize import scope_check
            self.assertEqual(sorted(path.name for path in notes.iterdir()), ["manifest.json", "plan.json"])
            self.assertEqual(answer["scope_check"], whole.structured_content["scope_check"])
            self.assertEqual((answer["scope_check"]["not_written"], "path" in answer["scope_check"]),
                             (scope_check.NO_STATE_ROOT, False))
            # With the run's state directory the whole report is written there, in a file of its own under
            # the plan's digest, and the receipt names it.
            state = Path(self.enterContext(TemporaryDirectory(prefix="nanolize-mcp-state-"))).resolve()
            stated = await client.call_tool("plan_capabilities", {**arguments, "plan_output": str(notes / "plan-stated.json"),
                                                                  "state_root": str(state)})
            self.assertFalse(stated.is_error, stated.content)
            receipt = stated.structured_content["scope_check"]
            self.assertEqual(Path(receipt["path"]),
                             scope_check.report_path(state, json.loads((notes / "plan-stated.json").read_text())))
            self.assertEqual(Path(receipt["path"]).parent, state / "scope-checks")
            report = json.loads(Path(receipt["path"]).read_text())
            self.assertIn("selection", report)
            self.assertEqual(scope_check.receipt(report, receipt["path"]), receipt)
            self.assertEqual({key: value for key, value in receipt.items() if key != "path"},
                             {key: value for key, value in answer["scope_check"].items() if key != "not_written"})
            self.assertEqual(sorted(path.name for path in notes.iterdir()), ["manifest.json", "plan-stated.json", "plan.json"])
            self.assertEqual(answer.get("notice"), whole.structured_content.get("notice"))  # said beside the plan, as before
            self.assertEqual(answer["plan_path"], str(notes / "plan.json"))
            self.assertEqual((answer["status"], answer["manifest_sha256"], answer["selection"]["kept"]),
                             (whole.structured_content["status"], whole.structured_content["manifest_sha256"], ["core"]))
            # What grows with the project is left out and named; the file is what a later tool takes.
            # The long note is in both; the plan's fixed list of limitations is a collection and goes whole.
            self.assertLessEqual({"manifest.capabilities", "capabilities"}, set(answer["left_out"]))
            self.assertEqual(answer["summary"], {"capabilities": 1, "kept": 1, "removed": 0, "retained_files": 2,
                                                 "inventory_files": 2, "checks": 1,  # access.py and check.py
                                                 "checks_needing_adaptation": 0, "retired_checks": 0,
                                                 "unverified_capabilities": 0, "warnings": 0})
            for name in answer["left_out"]:
                part, _, entry = name.partition(".")
                self.assertNotIn(entry or part, answer[part] if entry else answer)
            self.assertLess(len(json.dumps(answer)), len(json.dumps(whole.structured_content)) // 2)
            passed_back = await client.call_tool("audit_check_scope", {"path": str(self.project), "plan": answer})
            self.assertTrue(passed_back.is_error)
            self.assertIn("plan_path", str(passed_back.content))
            # A later tool takes the file.
            audited = await client.call_tool("audit_check_scope", {"path": str(self.project), "plan_path": answer["plan_path"]})
            self.assertFalse(audited.is_error, audited.content)
            self.assertEqual(audited.structured_content["issues"], [])
            # The audit answers counts and not its rows; the rows of one check come when it is named.
            self.assertEqual((audited.structured_content["left_out"], "checks" in audited.structured_content,
                              audited.structured_content["summary"]["checks"]), (["checks"], False, 1))
            named = await client.call_tool("audit_check_scope", {"path": str(self.project), "plan_path": answer["plan_path"],
                                                                 "check": "access"})
            self.assertEqual((named.structured_content["check"]["name"], named.structured_content["check"]["status"]),
                             ("access", "not_inspected"))
            unknown = await client.call_tool("audit_check_scope", {"path": str(self.project), "plan_path": answer["plan_path"],
                                                                   "check": "no-such"})
            self.assertTrue(unknown.is_error)
            self.assertIn("check names no check of this plan: no-such", str(unknown.content))
            unauthorized = await client.call_tool("capture_capability_baseline", {
                "path": str(self.project), "plan_path": answer["plan_path"]})
            self.assertTrue(unauthorized.is_error)  # for want of the authorization, not of the plan
            self.assertIn("allow_execution", str(unauthorized.content))
            self.assertFalse((self.project / "check.ran").exists())
            # One of the two, and a file that holds an object; an existing plan file is never replaced.
            for wrong, said in (({**arguments, "manifest": manifest}, "not both"), ({"path": str(self.project)}, "is required"),
                                ({"path": str(self.project), "manifest_path": str(notes / "missing.json")}, "manifest_path"),
                                ({"path": str(self.project), "manifest_path": str(notes)}, "ordinary file"),
                                ({**arguments, "plan_output": str(notes / "plan.json")}, "Plan output already exists"),
                                ({**arguments, "plan_output": str(self.project / "plan.json")}, ".nanolize"),
                                ({**arguments, "plan_output": str(notes / "plan.txt")}, ".json")):
                refused = await client.call_tool("plan_capabilities", wrong)
                self.assertTrue(refused.is_error, wrong)
                self.assertIn(said, str(refused.content))

    async def test_capability_tools_roundtrip_tree_pruning_and_regression(self):
        addon = self.project / "addon.py"
        addon.write_text("# optional output\n" * 100 + "def extra():\n    return 2\n")
        tests = self.project / "tests"
        tests.mkdir()
        (self.project / "check.py").rename(tests / "check.py")
        (tests / "check.py").write_text(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
            + (tests / "check.py").read_text())
        (tests / "optional.py").write_text(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
            "from addon import extra\nassert extra() == 2\n"
        )
        manifest = {
            "schema_version": 1,
            "name": "Access control",
            "goal": "Preserve the access contract",
            "capabilities": [
                {"id": "core", "label": "Allow members", "required": True, "paths": ["access.py"]},
                {"id": "extra", "label": "Optional output", "paths": ["addon.py"]},
            ],
            "checks": [
                {
                    "name": "access",
                    "argv": [sys.executable, "-B", "tests/check.py"],
                    "inputs": ["tests/check.py"],
                    "capabilities": ["core"],
                    "compare": "output",
                    "timeout": 10,
                },
                {
                    "name": "optional",
                    "argv": [sys.executable, "-B", "tests/optional.py"],
                    "capabilities": ["extra"],
                    "timeout": 10,
                },
            ],
        }
        async with Client(self.parameters, read_timeout_seconds=30) as client:
            evidence = await client.call_tool("discover_capabilities", {"path": str(self.project)})
            self.assertFalse(evidence.is_error, evidence.content)
            self.assertTrue(evidence.structured_content["requires_agent_mapping"])
            self.assertFalse((self.project / "check.ran").exists())
            view = self.project / ".nanolize/tree.html"
            planned = await client.call_tool(
                "plan_capabilities",
                {
                    "path": str(self.project),
                    "manifest": manifest,
                    "retain_percent": 50, "excluded": ["extra"],
                    "html_output": str(view),
                },
            )
            self.assertFalse(planned.is_error, planned.content)
            plan = planned.structured_content
            self.assertEqual(plan["selection"]["removed"], ["extra"])
            self.assertNotIn('id="budget-slider"', view.read_text())
            self.assertIn("Automatic simplification", view.read_text())
            denied = await client.call_tool(
                "capture_capability_baseline",
                {
                    "path": str(self.project),
                    "plan": plan,
                },
            )
            self.assertTrue(denied.is_error)
            self.assertFalse((self.project / "check.ran").exists())
            captured = await client.call_tool(
                "capture_capability_baseline",
                {
                    "path": str(self.project),
                    "plan": plan,
                    "allow_execution": True,
                },
            )
            self.assertFalse(captured.is_error, captured.content)
            self.assertEqual(captured.structured_content["verification_status"], "ready")
            audited = await client.call_tool("audit_check_scope", {"path": str(self.project), "plan": plan})
            self.assertFalse(audited.is_error, audited.content)
            self.assertEqual(audited.structured_content["issues"], [])
            installation_denied = await client.call_tool("check_installation", {
                "path": str(self.project),
                "checks": [{"name": "no-implicit-execution", "argv": ["{python}", "-c", "print('not authorized')"]}],
            })
            self.assertTrue(installation_denied.is_error)
            self.assertIn("allow_execution=True", installation_denied.content[0].text)
            baseline_path = captured.structured_content["baseline_path"]
            addon.unlink()
            verified = await client.call_tool(
                "verify_capability_scope",
                {
                    "path": str(self.project),
                    "baseline_path": baseline_path,
                    "allow_execution": True,
                    "html_output": str(self.project / ".nanolize/result.html"),
                },
            )
            self.assertFalse(verified.is_error, verified.content)
            data = verified.structured_content
            self.assertEqual(data["status"], "checks_passed")
            self.assertEqual(data["tests"]["retired"], 1)
            self.assertEqual(data["tests"]["passed"], 1)
            self.assertEqual(data["budget_status"], "met")
            self.assertTrue(Path(data["html_path"]).is_file())
            evidence_path = self.project / ".nanolize/mcp-verified.json"
            evidence_path.write_text(json.dumps(data))
            bundled = await client.call_tool("create_run_report", {
                "path": str(self.project), "verification_path": str(evidence_path),
                "output": str(self.project / ".nanolize/run.json"),
            })
            self.assertFalse(bundled.is_error, bundled.content)
            self.assertEqual(bundled.structured_content["status"], "unverified")
            self.assertEqual(bundled.structured_content["delivery"]["installation_status"], "not_run")
            (self.project / "access.py").write_text("def allowed(name):\n    return True\n")
            failed = await client.call_tool(
                "verify_capability_scope",
                {
                    "path": str(self.project),
                    "baseline_path": baseline_path,
                    "allow_execution": True,
                },
            )
            self.assertFalse(failed.is_error, failed.content)
            self.assertEqual(failed.structured_content["status"], "regressed")


if __name__ == "__main__":
    unittest.main()
