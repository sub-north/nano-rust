# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real HTTP public-gateway boundaries and offline fake-runner execution.

No test contacts a hosting provider, executes a model, or exposes a public port.
"""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import sys
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from nanolize import public_review
from nanolize.capabilities import plan_capabilities
from nanolize.execution_server import ReviewServer, _safe_receipt, start_execution_review
from nanolize.public_view import _public_plan, _read_payload
from nanolize.viewer import write_capability_view
import test_execution_server as fixtures
import test_tunnel_probe as probe_fixtures


class PublicProbeTests(unittest.TestCase):
    def test_probe_requires_exact_public_page_and_live_cookie_authenticated_api(self):
        page = probe_fixtures.Response(b"<html>Submit</html>")
        page.headers["Set-Cookie"] = public_review.COOKIE_NAME + "=public-session; Secure; HttpOnly; SameSite=Strict; Path=/"
        health = probe_fixtures.Response(json.dumps({"ready": True, "operation_contract_digest": "a" * 64}).encode())
        with patch.object(public_review, "build_opener") as factory:
            factory.return_value.open.side_effect = [page, health]
            self.assertTrue(public_review.verify_public_review("https://review.example.test", b"<html>Submit</html>", "a" * 64))
        requests = [call.args[0] for call in factory.return_value.open.call_args_list]
        self.assertEqual([request.full_url for request in requests],
            ["https://review.example.test/", "https://review.example.test/api/health"])
        self.assertTrue(all(request.get_header("Authorization") is None for request in requests))
        self.assertEqual(requests[1].get_header("Cookie"), public_review.COOKIE_NAME + "=public-session")

    def test_login_redirect_and_replacement_page_never_count_as_public_ready(self):
        for response in (HTTPError("https://review.example.test/", 302, "Login", {}, None),
                         probe_fixtures.Response(b"Please log in to ChatGPT")):
            with patch.object(public_review, "build_opener") as factory:
                if isinstance(response, Exception):
                    factory.return_value.open.side_effect = response
                else:
                    factory.return_value.open.return_value = response
                self.assertFalse(public_review.verify_public_review("https://review.example.test", b"<html>Submit</html>", "a" * 64))
                factory.return_value.open.assert_called_once()


class PublicReviewHTTPTests(unittest.TestCase):
    def setUp(self):
        fixtures.ReviewHTTPTests.setUp(self)
        output = self.base / "review.html"
        write_capability_view(_public_plan(plan_capabilities(self.root, self.manifest)), output,
            execution={"mode": "api", "submit_url": "/api/jobs",
                "operation_contract_digest": self.controller.operation_contract_digest})
        self.private = ReviewServer(self.controller, auth_token=self.secret, document=output.read_bytes())
        self.serve(self.private)
        self.gateway = public_review.PublicReviewServer(self.private.url, self.secret, output.read_bytes(),
            origin="https://review.example.test", manifest_sha256=self.controller.plan["manifest_sha256"],
            operation_contract_digest=self.controller.operation_contract_digest,
            state_path=self.base / "public-jobs.json")
        self.serve(self.gateway)
        self.cookie = self.request("/")[2]["Set-Cookie"].split(";", 1)[0]

    def serve(self, server):
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def request(self, path, body=None, *, headers=None, cookie=True, key="request-key", origin=True):
        connection = http.client.HTTPConnection("127.0.0.1", self.gateway.server_port, timeout=15)
        values = {"Host": "review.example.test"}
        if cookie and hasattr(self, "cookie"):
            values["Cookie"] = self.cookie if cookie is True else cookie
        if origin:
            values["Origin"] = "https://review.example.test"
        if body is not None:
            values.update({"Content-Type": "application/json", "Idempotency-Key": key})
        values.update(headers or {})
        raw = body if isinstance(body, str) else json.dumps(body) if body is not None else None
        try:
            connection.request("POST" if body is not None else "GET", path, body=raw, headers=values)
            response = connection.getresponse()
            return response.status, response.read(), dict(response.headers)
        finally:
            connection.close()

    def finish(self, job):
        deadline = time.monotonic() + 40
        while job["status"] in {"queued", "running"} and time.monotonic() < deadline:
            time.sleep(.05)
            code, raw, _ = self.request(job["status_url"])
            self.assertEqual(code, 200, raw)
            job = json.loads(raw)
        self.assertEqual(job["status"], "completed_with_gaps", job)
        return job

    def test_anonymous_page_has_live_submit_without_private_credentials(self):
        code, body, headers = self.request("/", cookie=False, origin=False)
        self.assertEqual(code, 200)
        self.assertIn(b"Submit", body)
        self.assertEqual(_read_payload(self.base / "review.html")["execution"]["submit_url"], "/api/jobs")
        self.assertIn("Secure", headers["Set-Cookie"])
        self.assertIn("HttpOnly", headers["Set-Cookie"])
        self.assertIn("SameSite=Strict", headers["Set-Cookie"])
        for private in (self.secret, self.private.control_token, str(self.root), str(self.base / "runner.py")):
            self.assertNotIn(private.encode(), body)
        self.assertEqual(self.request("/api/health")[0], 200)
        self.assertFalse((self.state / "jobs").exists())
        self.assertEqual(_safe_receipt({"url": "https://review.example.test/", "local_url": self.private.url,
            "auth_token": self.secret, "control_token": self.private.control_token}), {"url": "https://review.example.test/"})

    def test_origin_host_session_and_body_boundaries_never_execute(self):
        variants = [{"cookie": False}, {"origin": False},
            {"headers": {"Origin": "https://attacker.example"}},
            {"headers": {"Host": "attacker.example"}},
            {"headers": {"Authorization": "Bearer " + self.secret}},
            {"cookie": public_review.COOKIE_NAME + "=invalid"}]
        for kwargs in variants:
            with self.subTest(kwargs=list(kwargs)):
                self.assertEqual(self.request("/api/jobs", self.selection, **kwargs)[0], 403)
        self.assertEqual(self.request("/api/health", cookie=False)[0], 401)
        self.assertEqual(self.request("/", headers={"Host": "127.0.0.1"})[0], 403)
        for body in ["[]", '{"schema_version":3,"schema_version":3}', '{"x":NaN}']:
            self.assertEqual(self.request("/api/jobs", body)[0], 400)
        self.assertEqual(self.request("/api/jobs", "a" * (64 * 1024 + 1))[0], 413)
        self.assertEqual(self.request("/api/jobs", self.selection, headers={"Content-Type": "text/plain"})[0], 415)
        self.assertFalse((self.state / "jobs").exists())

    def test_private_and_arbitrary_routes_are_not_proxyable(self):
        for route in ("/_control/status", "/_control/stop", "/public-jobs.json", "/review.html",
                      "/api/jobs?url=https://attacker.example", "/api/jobs/" + "0" * 32):
            with self.subTest(route=route):
                self.assertEqual(self.request(route)[0], 404)
        self.assertEqual(self.request("/_control/stop", {}, headers={"Authorization": "Bearer " + self.private.control_token})[0], 404)
        chat = {"messages": [{"role": "user", "text": "Keep everything"}], "selection": {"locked": [], "excluded": []}}
        self.assertEqual(self.request("/api/chat", chat)[0], 404)  # the review chat is on the owner's local page only
        self.assertTrue(self.private.ready)

    def test_manifest_contract_and_configuration_cannot_be_overridden(self):
        for changed, code in (({"manifest_sha256": "0" * 64}, 409),
                              ({"operation_contract_digest": "0" * 64}, 409),
                              ({"runner_argv": ["false"]}, 400),
                              ({"retain_percent": "50"}, 400),
                              ({"retain_percent": -1}, 400),
                              ({"schema_version": 1}, 400)):
            self.assertEqual(self.request("/api/jobs", {**self.selection, **changed})[0], code)
        self.assertFalse((self.state / "jobs").exists())
        self.assertEqual(self.gateway.state["submissions"], {})

    def test_submit_runs_offline_runner_once_and_caps_new_selections(self):
        with ThreadPoolExecutor(2) as pool:
            answers = list(pool.map(lambda key: self.request("/api/jobs", self.selection, key=key), ["first", "second"]))
        self.assertTrue(all(code == 202 for code, _, _ in answers), answers)
        jobs = [json.loads(raw) for _, raw, _ in answers]
        self.assertEqual(jobs[0]["job_id"], jobs[1]["job_id"])
        self.assertEqual(self.request("/api/jobs", {**self.selection, "retain_percent": 100}, key="different")[0], 429)
        self.assertEqual(self.request("/api/jobs", {**self.selection, "retain_percent": 100}, key="second")[0], 409)
        complete = self.finish(jobs[0])
        duplicate_code, duplicate_raw, _ = self.request("/api/jobs", self.selection, key="third")
        self.assertEqual(duplicate_code, 202)
        duplicate = json.loads(duplicate_raw)
        self.assertEqual(complete["job_id"], duplicate["job_id"])
        self.assertEqual(len(list((self.state / "jobs" / "jobs").iterdir())), 1)
        self.assertNotIn(self.secret, json.dumps(complete))
        self.assertNotIn(str(self.root), json.dumps(complete))
        self.assertEqual((self.root / "core.py").read_text(), "def answer():\n    x=42\n    return x\n")

    def test_only_submitting_browser_can_control_job(self):
        code, raw, _ = self.request("/api/jobs", self.selection)
        self.assertEqual(code, 202, raw)
        job = self.finish(json.loads(raw))
        other = self.request("/", cookie=False)[2]["Set-Cookie"].split(";", 1)[0]
        duplicate = json.loads(self.request("/api/jobs", self.selection, cookie=other, key="other-browser")[1])
        self.assertEqual(duplicate["job_id"], job["job_id"])
        action = {"operation_contract_digest": self.controller.operation_contract_digest}
        for operation in ("cancel", "resume", "cleanup"):
            with patch.object(self.controller, operation, return_value=job) as method:
                path = job["status_url"] + "/" + operation
                self.assertEqual(self.request(path, action, cookie=other)[0], 403)
                self.assertEqual(self.request(path, action, origin=False)[0], 403)
                self.assertEqual(self.request(path, action)[0], 202)
                # A visitor's cancel and resume say so: neither records nor undoes the owner's stop.
                method.assert_called_once_with(job["job_id"], **({} if operation == "cleanup" else {"visitor": True}))

    def test_lost_upstream_reply_keeps_quota_and_retries_same_job(self):
        upstream = self.gateway.upstream
        def lost_reply(path, body=None, key=None):
            result = upstream(path, body, key)
            if body is not None:
                raise TimeoutError("Simulated reply lost after acceptance")
            return result
        with patch.object(self.gateway, "upstream", side_effect=lost_reply):
            self.assertEqual(self.request("/api/jobs", self.selection)[0], 503)
        self.assertEqual(self.request("/api/jobs", {**self.selection, "retain_percent": 100}, key="new")[0], 429)
        code, raw, _ = self.request("/api/jobs", self.selection)
        self.assertEqual(code, 202, raw)
        self.finish(json.loads(raw))
        self.assertEqual(len(list((self.state / "jobs" / "jobs").iterdir())), 1)

    def test_missing_public_provider_fails_before_service_creation(self):
        manifest = {**self.manifest, "checks": [*self.manifest["checks"], {
            "name": "optional-contract", "capabilities": ["extra"], "compare": "output",
            "argv": [sys.executable, "-B", "-c", "from extra import optional; assert optional() is True; print(optional())"]}]}
        with self.assertRaisesRegex(ValueError, "cloudflared"):
            start_execution_review(self.root, manifest, self.base / "new-state",
                runner_argv=self.argv, allow_execution=True, strategy="fixed", public=True,
                cloudflared=str(self.base / "missing-cloudflared"))
        self.assertFalse((self.base / "new-state" / "reviews").exists())

    def test_a_public_review_is_not_started_on_checks_no_job_can_freeze(self):
        # The owner who starts it is told the check and the file, as an owner's own submission is.
        manifest = {**self.manifest, "checks": [*self.manifest["checks"], {
            "name": "optional-compiles", "capabilities": ["extra"], "compare": "exit",
            "argv": [sys.executable, "-m", "py_compile", "extra.py"]}]}
        with self.assertRaisesRegex(ValueError, r"Public Submit is not ready.*check_freezes_production_source\. "
                                                r"Check optional-compiles would freeze production source.*\(extra\.py\)"):
            start_execution_review(self.root, manifest, self.base / "new-state",
                runner_argv=self.argv, allow_execution=True, strategy="fixed", public=True,
                cloudflared=str(self.base / "missing-cloudflared"))
        self.assertFalse((self.base / "new-state" / "reviews").exists())

    def test_a_review_is_public_only_when_asked(self):
        # Safety recheck (F8): public=True was the default of the tool an agent calls, so a review
        # that named nothing got a public link with a live Submit.
        import inspect
        from nanolize import mcp_server
        for operation in (start_execution_review, mcp_server.start_execution_review):
            self.assertIs(inspect.signature(operation).parameters["public"].default, False)
        # A call written for the old default is told, and nothing is started for it.
        for options in ({"public_origin": "https://review.example.test"}, {"cloudflared": "/usr/bin/cloudflared"},
                        {"public_port": 8443}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "pass public=True"):
                start_execution_review(self.root, self.manifest, self.base / "new-state", runner_argv=self.argv,
                                       allow_execution=True, strategy="fixed", **options)
        self.assertFalse((self.base / "new-state" / "reviews").exists())

    def test_sparse_check_mappings_fail_before_publishing_explicit_full_selection(self):
        # A nonempty list of checks is insufficient: explicitly requested full scope also
        # retains Extra, whose direct behavior contract is absent in this fixture.
        with self.assertRaisesRegex(ValueError, "default selection.*selected_leaf_checks_missing"):
            start_execution_review(self.root, self.manifest, self.base / "new-state",
                runner_argv=self.argv, allow_execution=True, strategy="fixed", scope_preset="all",
                public=True, public_origin="https://review.example.test")
        self.assertFalse((self.base / "new-state" / "reviews").exists())

    def test_default_core_readiness_does_not_require_unselected_feature_checks(self):
        # Stop before creating a service or contacting a host, after readiness.
        with patch.object(public_review, "validate_public_options", side_effect=RuntimeError("scope ready")) as publish:
            with self.assertRaisesRegex(RuntimeError, "scope ready"):
                start_execution_review(self.root, self.manifest, self.base / "new-state",
                    runner_argv=self.argv, allow_execution=True, strategy="fixed",
                    public=True, public_origin="https://review.example.test")
        publish.assert_called_once()
        self.assertFalse((self.base / "new-state" / "reviews").exists())

    def test_public_review_requires_check_contracts_before_publishing(self):
        manifest = {**self.manifest, "checks": []}
        with self.assertRaisesRegex(ValueError, "explicit verification checks"):
            start_execution_review(self.root, manifest, self.base / "new-state",
                runner_argv=self.argv, allow_execution=True, strategy="fixed",
                public=True, public_origin="https://review.example.test")
        self.assertFalse((self.base / "new-state" / "reviews").exists())

    def test_configured_origin_startup_failure_closes_gateway(self):
        review = public_review.PublicReview(self.private, self.base / "configured",
            manifest_sha256=self.controller.plan["manifest_sha256"], origin="https://review.example.test")
        with patch.object(public_review, "verify_public_review", return_value=False), patch.object(public_review, "STARTUP_TIMEOUT", .01):
            with self.assertRaisesRegex(OSError, "anonymously"):
                review.start()
        self.assertFalse(review.alive())
        with self.assertRaises(OSError):
            connection = http.client.HTTPConnection("127.0.0.1", review.gateway.server_port, timeout=1)
            try:
                connection.request("GET", "/")
            finally:
                connection.close()

    def test_owned_tunnel_lifetime_stops_process_and_gateway(self):
        script = self.base / "fake-cloudflared"
        script.write_text("#!" + sys.executable + "\nimport time\nprint('https://offline-test.trycloudflare.com',flush=True)\ntime.sleep(60)\n")
        script.chmod(0o700)
        review = public_review.PublicReview(self.private, self.base / "tunneled",
            manifest_sha256=self.controller.plan["manifest_sha256"], cloudflared=str(script))
        self.addCleanup(review.stop)
        with patch.object(public_review, "verify_public_review", return_value=True) as probe:
            receipt = review.start()
        probe.assert_called_once()
        self.assertTrue(review.alive())
        self.assertEqual(receipt["url"], "https://offline-test.trycloudflare.com/")
        self.assertEqual(receipt["lifetime"], "review_service")
        self.assertIsNone(receipt["expires_at"])
        self.assertEqual(receipt["public_max_jobs"], 1)
        review.stop()
        self.assertIsNotNone(review.tunnel.poll())
        self.assertFalse(review.thread.is_alive())
        state = json.loads((self.base / "tunneled" / "public-process.json").read_text())
        self.assertEqual(state["status"], "stopped")


if __name__ == "__main__":
    unittest.main()
