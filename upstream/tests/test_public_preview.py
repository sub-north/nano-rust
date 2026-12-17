# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise real detached workers with a fake tunnel and actual loopback HTTP."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest.mock import patch

from nanolize import public_preview as preview
from nanolize.capabilities import plan_capabilities
from nanolize.viewer import write_capability_view


class PublicPreviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="nanolize-preview-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.environment = patch.dict(os.environ, {"XDG_STATE_HOME": str(self.root / "state")})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.addCleanup(self.stop_workers)
        project = self.root / "project"
        project.mkdir()
        (project / "core.py").write_text("def run():\n    return 1\n")
        (project / ".env").write_text("PRIVATE_SOURCE_SHOULD_NOT_BE_SERVED")
        plan = plan_capabilities(
            project,
            {
                "schema_version": 1,
                "name": "Public example",
                "goal": "Show a task tree",
                "capabilities": [
                    {"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}
                ],
            },
            retain_percent=100,
        )
        self.html = self.root / "tree.html"
        write_capability_view(plan, self.html)
        self.binary = self.root / "fake-cloudflared"
        self.binary.write_text(
            f"#!{sys.executable}\n"
            "import os,time\n"
            "assert 'TUNNEL_TOKEN' not in os.environ\n"
            "print('https://unit-preview.trycloudflare.com', flush=True)\n"
            "print('Registered tunnel connection', flush=True)\n"
            "time.sleep(60)\n"
        )
        self.binary.chmod(0o700)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.probes = 0

    def stop_workers(self):
        for path in preview._state_root().glob("*/state.json"):
            try:
                preview.stop_capability_preview(path.parent.name)
            except (OSError, ValueError):
                pass

    def state(self, identity):
        return json.loads((preview._directory(identity) / "state.json").read_text())

    def real_origin_probe(self, url, expected_sha256, timeout=3):
        self.probes += 1
        state_files = list(preview._state_root().glob("*/state.json"))
        state = json.loads(state_files[-1].read_text())
        endpoint = f"http://127.0.0.1:{state['origin_port']}" + urllib.parse.urlsplit(url).path
        with self.opener.open(endpoint, timeout=timeout) as response:
            content = response.read()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers["Cache-Control"], "no-store, max-age=0")
            self.assertIn("noindex", response.headers["X-Robots-Tag"])
            self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
        self.assertIn(b'data-nanolize-public="true"', content)
        self.assertNotIn(b"PRIVATE_SOURCE_SHOULD_NOT_BE_SERVED", content)
        return hashlib.sha256(content).hexdigest() == expected_sha256

    def start(self, ttl=30):
        with patch("nanolize.tunnel_probe.verify_public_url", side_effect=self.real_origin_probe):
            return preview.share_capability_preview(self.html, ttl, str(self.binary))

    def test_worker_serves_only_redacted_page_and_status_has_no_control_secrets(self):
        with patch.dict(os.environ, {"TUNNEL_TOKEN": "must-not-reach-the-provider"}):
            result = self.start()
        self.assertEqual(result["status"], "ready")
        self.assertRegex(
            result["public_url"],
            r"^https://unit-preview\.trycloudflare\.com/preview/[a-f0-9]{32}/$",
        )
        self.assertGreater(self.probes, 0)
        self.assertNotIn("control_token", result)
        self.assertNotIn("control_port", result)
        self.assertNotIn("worker_pid", result)
        state = self.state(result["preview_id"])
        origin = f"http://127.0.0.1:{state['origin_port']}"
        for path in [
            "/",
            "/.env",
            "/core.py",
            "/stop",
            "/ready",
            "/config.json",
            "/preview/../.env",
        ]:
            with self.subTest(path=path), self.assertRaises(urllib.error.HTTPError) as failure:
                self.opener.open(origin + path, timeout=2)
            self.assertEqual(failure.exception.code, 404)
        with self.assertRaises(urllib.error.HTTPError) as denied:
            self.opener.open(f"http://127.0.0.1:{state['control_port']}/stop", timeout=2)
        self.assertEqual(denied.exception.code, 403)
        status = preview.capability_preview_status(result["preview_id"])
        self.assertEqual(status, result)
        self.assertEqual((preview._directory(result["preview_id"]).stat().st_mode & 0o777), 0o700)
        config = preview._directory(result["preview_id"]) / "config.json"
        self.assertEqual(config.stat().st_mode & 0o777, 0o600)

    def test_status_does_not_report_ready_until_https_content_is_verified(self):
        def probe(url, expected_sha256):
            state_file = next(preview._state_root().glob("*/state.json"))
            status = preview.capability_preview_status(state_file.parent.name)
            self.assertEqual(status["status"], "starting")
            self.assertEqual(status["public_url"], url)
            return self.real_origin_probe(url, expected_sha256)

        with patch("nanolize.tunnel_probe.verify_public_url", side_effect=probe):
            started = preview.share_capability_preview(self.html, 30, str(self.binary))
        self.assertEqual(
            preview.capability_preview_status(started["preview_id"])["status"], "ready"
        )

    def test_manual_stop_closes_origin_and_is_idempotent(self):
        started = self.start()
        state = self.state(started["preview_id"])
        result = preview.stop_capability_preview(started["preview_id"])
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(preview.stop_capability_preview(started["preview_id"]), result)
        with self.assertRaises(urllib.error.URLError):
            self.opener.open(f"http://127.0.0.1:{state['origin_port']}/", timeout=1)
        with self.assertRaises(ProcessLookupError):
            os.kill(state["tunnel_pid"], 0)

    def test_ttl_closes_server_without_the_original_caller(self):
        started = self.start(ttl=3)
        state = self.state(started["preview_id"])
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            status = preview.capability_preview_status(started["preview_id"])
            if status["status"] == "expired":
                break
            time.sleep(0.05)
        self.assertEqual(status["status"], "expired")
        with self.assertRaises(urllib.error.URLError):
            self.opener.open(f"http://127.0.0.1:{state['origin_port']}/", timeout=1)

    def test_unverified_public_url_times_out_and_cleans_up_worker(self):
        with (
            patch.object(preview, "STARTUP_TIMEOUT", 0.6),
            patch("nanolize.tunnel_probe.verify_public_url", return_value=False),
            self.assertRaisesRegex(ValueError, "startup window"),
        ):
            preview.share_capability_preview(self.html, 30, str(self.binary))
        records = list(preview._state_root().glob("*/state.json"))
        self.assertEqual(len(records), 1)
        state = json.loads(records[0].read_text())
        self.assertEqual(state["status"], "stopped")
        if "origin_port" in state:
            with self.assertRaises(urllib.error.URLError):
                self.opener.open(f"http://127.0.0.1:{state['origin_port']}/", timeout=1)

    def test_provider_exit_is_reported_without_a_false_ready_receipt(self):
        self.binary.write_text(f"#!{sys.executable}\nraise SystemExit(4)\n")
        with self.assertRaisesRegex(ValueError, "cloudflared exited"):
            preview.share_capability_preview(self.html, 30, str(self.binary))
        state_file = next(preview._state_root().glob("*/state.json"))
        state = json.loads(state_file.read_text())
        self.assertEqual(state["status"], "failed")

    def test_invalid_lifetime_or_missing_binary_does_not_start_a_service(self):
        for ttl in [0, -1, 86401, True, 1.5, "30"]:
            with self.subTest(ttl=ttl), self.assertRaises(ValueError):
                preview.share_capability_preview(self.html, ttl, str(self.binary))
        with (
            patch("nanolize.public_preview.shutil.which", return_value=None),
            patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "missing-cache")}),
            self.assertRaisesRegex(ValueError, "Install cloudflared"),
        ):
            preview.share_capability_preview(self.html)
        self.assertFalse(preview._state_root().exists())

    def test_preview_identifiers_cannot_select_arbitrary_paths(self):
        for identity in ["../other", "/etc/passwd", "", "f" * 31, "g" * 32, True]:
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                preview.capability_preview_status(identity)

    def test_cli_status_and_stop_work_from_separate_processes(self):
        started = self.start()
        for command, expected in [("preview-status", "ready"), ("preview-stop", "stopped")]:
            result = subprocess.run(
                [sys.executable, "-m", "nanolize", command, started["preview_id"], "--json"],
                text=True,
                capture_output=True,
                timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], expected)


if __name__ == "__main__":
    unittest.main()
