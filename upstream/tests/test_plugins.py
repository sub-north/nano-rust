# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check runtime version binding and declared plugin startup commands."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import io
import json
import sys
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_launcher():
    spec = importlib.util.spec_from_file_location(
        "nanolize_plugin_launcher_under_test", ROOT / "scripts" / "plugin_mcp_launcher.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PluginLauncherTests(unittest.TestCase):
    def test_missing_or_wrong_runtime_never_installs_or_starts(self):
        for installed in [None, "0.0.9", "0.2.0", "0.3.0", "9999.0.0"]:
            with self.subTest(installed=installed):
                launcher = load_launcher()
                stdout, stderr = io.StringIO(), io.StringIO()
                version_mock = (
                    patch.object(
                        launcher, "version", side_effect=importlib.metadata.PackageNotFoundError
                    )
                    if installed is None
                    else patch.object(launcher, "version", return_value=installed)
                )
                with version_mock, patch.object(launcher.os, "execv") as execute, \
                        patch.object(launcher.shutil, "which", return_value=None) as looked:
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        self.assertEqual(launcher.main(), 1)
                execute.assert_not_called()
                looked.assert_called_once_with("nanolize")
                self.assertEqual(stdout.getvalue(), "")
                self.assertIn("nanolize==1.0", stderr.getvalue())
                self.assertIn("no `nanolize` command is on PATH", stderr.getvalue())
                self.assertIn("-m pip install", stderr.getvalue())

    def test_a_runtime_in_an_environment_of_its_own_is_started_through_its_command_on_path(self):
        # "python3" as the client finds it is seldom the environment nanolize was installed in.
        for installed in [None, "0.3.0"]:
            with self.subTest(installed=installed):
                launcher = load_launcher()
                stdout, stderr = io.StringIO(), io.StringIO()
                version_mock = (
                    patch.object(
                        launcher, "version", side_effect=importlib.metadata.PackageNotFoundError
                    )
                    if installed is None
                    else patch.object(launcher, "version", return_value=installed)
                )
                with version_mock, patch.object(launcher.os, "execv") as execute, \
                        patch.object(launcher.shutil, "which", return_value="/venv/bin/nanolize"):
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        self.assertEqual(launcher.main(), 0)
                # The command checks its own version against the plugin's (cli: plugin-serve).
                execute.assert_called_once_with(
                    "/venv/bin/nanolize",
                    ["/venv/bin/nanolize", "plugin-serve", "--expected-version", "1.0"],
                )
                self.assertEqual((stdout.getvalue(), stderr.getvalue()), ("", ""))

    def test_matching_runtime_reuses_the_current_python_for_version_checked_cli(self):
        try:
            import mcp.server  # noqa: F401
        except ImportError:
            self.skipTest("Install nanolize's MCP dependency")
        launcher = load_launcher()
        stdout = io.StringIO()
        with patch.object(launcher, "version", return_value="1.0"), \
                patch.object(launcher.shutil, "which", return_value="/elsewhere/bin/nanolize") as looked:
            with patch.object(launcher.os, "execv") as execute, redirect_stdout(stdout):
                self.assertEqual(launcher.main(), 0)
        looked.assert_not_called()  # the interpreter's own installation comes first
        execute.assert_called_once_with(
            sys.executable,
            [
                sys.executable,
                "-m",
                "nanolize",
                "plugin-serve",
                "--expected-version",
                "1.0",
            ],
        )
        self.assertEqual(stdout.getvalue(), "")

    def test_manifests_bind_both_clients_to_the_same_skill_and_runtime_version(self):
        antigravity = json.loads((ROOT / ".antigravity-plugin" / "plugin.json").read_text())
        claude = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())
        codex = json.loads((ROOT / ".codex-plugin" / "plugin.json").read_text())
        self.assertEqual(antigravity["name"], "nanolize")
        pi_pkg = json.loads((ROOT / "package.json").read_text())
        self.assertEqual(claude["skills"], codex["skills"])
        self.assertTrue((ROOT / claude["skills"] / "simplify-code" / "SKILL.md").is_file())
        self.assertEqual(antigravity["version"], "1.0")
        # A manifest that names a license names the project's (pyproject.toml), and no other.
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["license"]
        for manifest in (antigravity, claude, codex, pi_pkg):
            self.assertEqual(manifest.get("license", project), project)
        self.assertEqual(claude["version"], "1.0")
        self.assertEqual(codex["version"], claude["version"])
        self.assertEqual(pi_pkg["version"], claude["version"])
        self.assertIn("pi-package", pi_pkg["keywords"])
        self.assertEqual(pi_pkg["pi"]["skills"], ["./skills"])
        self.assertEqual(pi_pkg["pi"]["extensions"], ["./.pi/extensions/nanolize.ts"])
        self.assertTrue((ROOT / ".pi" / "extensions" / "nanolize.ts").is_file())
        self.assertEqual(
            claude["mcpServers"]["nanolize"]["args"],
            [
                "${CLAUDE_PLUGIN_ROOT}/scripts/plugin_mcp_launcher.py",
            ],
        )
        agy_mcp = json.loads((ROOT / "mcp_config.json").read_text())["mcpServers"]["nanolize"]
        self.assertEqual(agy_mcp["command"], "python3")
        self.assertEqual(agy_mcp["args"], ["${PLUGIN_ROOT}/scripts/plugin_mcp_launcher.py"])
        self.assertEqual(sorted(agy_mcp), ["args", "command"])
        mcp_path = ROOT / codex["mcpServers"]
        declaration = json.loads(mcp_path.read_text())["mcpServers"]["nanolize"]
        self.assertEqual(declaration["command"], "nanolize")
        self.assertEqual(
            declaration["args"],
            [
                "plugin-serve",
                "--expected-version",
                codex["version"],
            ],
        )
        self.assertNotIn("cwd", declaration)

    def test_codex_gives_the_plugins_server_what_the_schedulers_client_finds_its_controller_by(self):
        # Codex starts a plugin's server with a reduced environment. On a cluster whose scheduler client finds its
        # controller through SLURM_CONF alone the server had no scheduler: pair on was refused on eight
        # repositories ("none can be used", then sinfo's own error), while the same command answered in the
        # session's shell. The manifest names the variables Codex is to pass on: the ones a job's worker carries.
        from nanolize import check_executor
        declaration = json.loads((ROOT / ".codex-plugin" / "mcp.json").read_text())["mcpServers"]["nanolize"]
        self.assertEqual(declaration.get("env_vars"), list(check_executor.CLIENT_ENVIRONMENT))  # before: not there
        # Names only: no value of this machine's is written into a manifest that is shipped.
        self.assertNotIn("env", declaration)
        # Claude Code starts a plugin's server with its own environment: nothing is to be named there, and a
        # variable named in "env" would have to exist on every machine.
        claude = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())["mcpServers"]["nanolize"]
        self.assertEqual(sorted(claude), ["args", "command"])


if __name__ == "__main__":
    unittest.main()
