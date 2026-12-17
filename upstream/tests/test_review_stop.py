# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""review-stop on a review service that has already stopped.

Field reports (3 runs): after its job was delivered the service ended by itself and recorded that;
``nanolize review-stop`` then found the port closed and answered ``status: unavailable`` with exit
code 1, as if stopping had failed. No service runs here: a review directory holds the records a
service leaves, and its control address is a closed port or a small local responder.
"""
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import socket
import tempfile
import threading
import unittest

from nanolize.cli import main
from nanolize.execution_server import execution_review_status, stop_execution_review

REVIEW = "c" * 32


def closed_port():
    """A loopback port nothing listens on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class ReviewStopTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.state = Path(temporary.name) / "state"
        self.directory = self.state / "reviews" / REVIEW
        self.directory.mkdir(parents=True)
        (self.directory / "control.json").write_text(json.dumps({"token": "control"}))

    def record(self, status, port=None, **fields):
        """The receipt a service left with ``status``, its control address on ``port``."""
        url = "http://127.0.0.1:" + str(port or closed_port())
        (self.directory / "receipt.json").write_text(json.dumps({
            "review_id": REVIEW, "status": status, "url": url, "local_url": url, "public": False, "api_only": True,
            "state_root": str(self.state), **fields}))

    def stop(self):
        """``nanolize review-stop``: its exit code and what it printed."""
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(["review-stop", REVIEW, "--state-root", str(self.state), "--json"])
        return code, json.loads(output.getvalue())

    def responder(self, answer):
        """A control channel that answers every request with ``answer`` and stops nothing."""
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            do_GET = do_POST

            def log_message(self, *args):
                pass
        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    def test_stopping_a_service_that_recorded_its_own_stop_reports_stopped(self):
        self.record("stopped")  # its job needed nothing more, so the service ended by itself
        code, result = self.stop()
        # Before: {"status": "unavailable"} with exit code 1.
        self.assertEqual((code, result["status"], result["already_stopped"]), (0, "stopped", True))
        self.assertEqual(json.loads((self.directory / "receipt.json").read_text())["status"], "stopped")
        self.assertEqual(self.stop()[0], 0)  # and again

    def test_a_service_recorded_as_ready_that_cannot_be_reached_is_not_reported_stopped(self):
        self.record("ready")  # alive as far as its records say, yet nothing answers
        code, result = self.stop()
        self.assertEqual((code, result["status"]), (1, "unavailable"))
        self.assertNotIn("already_stopped", result)
        self.assertEqual(json.loads((self.directory / "receipt.json").read_text())["status"], "ready")

    def test_a_service_that_answers_and_does_not_stop_is_not_reported_stopped(self):
        self.record("ready", self.responder({"status": "ready"}))
        code, result = self.stop()
        self.assertEqual((code, result["status"]), (1, "ready"))

    def test_a_service_that_stops_when_asked_is_stopped_and_not_already_stopped(self):
        self.record("ready", self.responder({"status": "stopped"}))
        code, result = self.stop()
        self.assertEqual((code, result["status"]), (0, "stopped"))
        self.assertNotIn("already_stopped", result)

    def test_a_service_that_failed_stays_failed(self):
        self.record("failed", error="Review service could not keep its page reachable", public=True)
        self.assertEqual(stop_execution_review(self.state, REVIEW)["status"], "failed")

    def test_the_status_of_a_stopped_local_service_is_what_it_was(self):
        self.record("stopped")
        self.assertEqual(execution_review_status(self.state, REVIEW)["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
