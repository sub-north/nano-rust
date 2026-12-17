# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded anonymous review gateway; execution credentials stay on loopback.

A public link grants permission to submit the owner's fixed review, subject to
its job quota. It does not grant arbitrary execution or access to local files.
The browser that first submits a selection owns that job's controls, under its
owner's: a job the owner held or cancelled is not resumed by the browser.
"""
from __future__ import annotations

import hashlib
import hmac
import http.client
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import queue
import re
import secrets
import threading
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .records import digest, loads_strict, read_json, write_json
from .modes import validate_selection
from .public_preview import _binary, _ORIGIN, start_tunnel, stop_tunnel

MAX_BODY = 64 * 1024
MAX_RESPONSE = 16 * 1024 * 1024
MAX_REQUEST_KEYS = 1024
STARTUP_TIMEOUT = 90
COOKIE_NAME = "__Host-nanolize-review"
JOB_ROUTE = re.compile(r"/api/jobs/([a-f0-9]{32})(?:/(cancel|resume|cleanup))?\Z")
# Marks every request the gateway brings to the review service as a visitor's: a visitor's cancel is
# not the owner's, and a visitor's resume never undoes the owner's hold or cancel (execution_server._visitor).
VISITOR = "X-Nanolize-Visitor"


def public_origin(value):
    """Accept one explicit HTTPS origin, never a path, credential, or redirect."""
    if not isinstance(value, str) or not value.isascii() or any(ord(c) <= 32 for c in value):
        raise ValueError("public_origin must be an HTTPS origin")
    parsed = urlsplit(value)
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("Invalid public_origin port") from error
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.path not in ("", "/")
            or parsed.query or parsed.fragment or "?" in value or "#" in value
            or port == 0 or not re.fullmatch(r"[A-Za-z0-9.-]+(?::[0-9]+)?", parsed.netloc)):
        raise ValueError("public_origin must contain only an HTTPS hostname and optional port")
    return "https://" + parsed.netloc.lower()


def validate_public_options(*, origin=None, cloudflared=None, max_jobs=1, port=0):
    if type(max_jobs) is not int or not 1 <= max_jobs <= 100:
        raise ValueError("public_max_jobs must be an integer between 1 and 100")
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("public_port must be between 0 and 65535")
    if origin:
        return public_origin(origin), None
    try:
        return None, _binary(cloudflared)
    except OSError as error:
        raise ValueError("cloudflared executable was not found; install it or pass a valid --cloudflared PATH") from error


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def verify_public_review(origin, document, contract, *, timeout=5):
    """Anonymous HTTPS probe: exact page, secure session and working API.

    Redirects (including login redirects) are failures. This never submits a job.
    """
    opener = build_opener(_NoRedirect())
    try:
        with opener.open(Request(origin + "/", headers={"Accept-Encoding": "identity"}), timeout=timeout) as response:
            if response.status != 200 or response.read(MAX_RESPONSE + 1) != document:
                return False
            raw_cookie = response.headers.get("Set-Cookie", "")
        cookie = SimpleCookie()
        cookie.load(raw_cookie)
        value = cookie.get(COOKIE_NAME)
        if not value or not value["secure"] or not value["httponly"]:
            return False
        request = Request(origin + "/api/health", headers={
            "Cookie": COOKIE_NAME + "=" + value.value, "Origin": origin})
        with opener.open(request, timeout=timeout) as response:
            health = loads_strict(response.read(MAX_BODY + 1))
            return (response.status == 200 and isinstance(health, dict) and health.get("ready") is True
                    and health.get("operation_contract_digest") == contract)
    except (OSError, URLError, ValueError, CookieError, http.client.HTTPException):
        return False


class PublicReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, private_url, private_token, document, *, manifest_sha256,
                 operation_contract_digest, state_path, max_jobs=1, origin=None, port=0):
        if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", private_url):
            raise ValueError("Public reviews require a fixed private loopback API")
        if type(max_jobs) is not int or not 1 <= max_jobs <= 100:
            raise ValueError("public_max_jobs must be an integer between 1 and 100")
        self.private_port = urlsplit(private_url).port
        self.private_token, self.document = private_token, document
        self.manifest_sha256, self.contract = manifest_sha256, operation_contract_digest
        self.state_path = Path(state_path)
        self.max_jobs, self.origin = max_jobs, public_origin(origin) if origin else None
        self.lock = threading.Lock()
        if self.state_path.exists():
            self.state = read_json(self.state_path)
            if self.state.get("manifest_sha256") != manifest_sha256 or self.state.get("contract") != operation_contract_digest:
                raise ValueError("Public review state belongs to a different review")
        else:
            self.state = {"secret": secrets.token_hex(32), "namespace": secrets.token_hex(16),
                "manifest_sha256": manifest_sha256, "contract": operation_contract_digest,
                "submissions": {}, "keys": {}}
            write_json(self.state_path, self.state)
        super().__init__(("127.0.0.1", port), PublicReviewHandler)
        self.url = "http://127.0.0.1:" + str(self.server_port)

    def sign(self, identity):
        return identity + "." + hmac.new(bytes.fromhex(self.state["secret"]), identity.encode(), hashlib.sha256).hexdigest()

    def session(self, headers):
        if len(headers.get_all("Cookie", [])) != 1:
            return None
        try:
            cookie = SimpleCookie()
            cookie.load(headers["Cookie"])
            value = cookie[COOKIE_NAME].value
            if not re.fullmatch(r"[a-f0-9]{32}\.[a-f0-9]{64}", value):
                return None
            identity = value.split(".")[0]
            if hmac.compare_digest(self.sign(identity), value):
                return hashlib.sha256(identity.encode()).hexdigest()
        except (KeyError, ValueError, CookieError):
            pass
        return None

    def upstream(self, path, body=None, key=None):
        # Fixed origin and explicit routes: never forward cookies, Host, Origin,
        # user-provided Authorization, or response headers from the private API. What
        # it brings is a visitor's (the owner's own submission is answered by the service).
        connection = http.client.HTTPConnection("127.0.0.1", self.private_port, timeout=30)
        headers = {"Authorization": "Bearer " + self.private_token, VISITOR: "1"}
        raw = None
        if body is not None:
            raw = json.dumps(body, allow_nan=False).encode()
            headers["Content-Type"] = "application/json"
        if key:
            headers["Idempotency-Key"] = key
        try:
            connection.request("POST" if body is not None else "GET", path, body=raw, headers=headers)
            response = connection.getresponse()
            raw_response = response.read(MAX_RESPONSE + 1)
            if len(raw_response) > MAX_RESPONSE:
                raise ValueError("Private response exceeds size limit")
            value = loads_strict(raw_response)
            if not isinstance(value, dict):
                raise ValueError("Invalid private response")
            return response.status, value
        finally:
            connection.close()

    def submit(self, selection, key, session, upstream=None):
        """Take one submission within this review's quota: (HTTP status, answer). ``upstream`` stands
        in for the private API: the review service gives its own when it brings the owner's
        submission here (execution_server.ReviewHandler._owner_submit), so that submission is
        counted and answered like a browser's.

        One selection is one submission, however it is written. The job of a
        submission belongs to the session that made it, and to no other: the review service
        answers a selection it already has a job for with that job (ReviewHandler._known), and
        such an answer is given as a repeat is, binding nothing and counting nothing."""
        upstream = upstream or self.upstream
        chosen = dict(selection)
        # The written reason for a selection the scope check would refuse goes on to the service and is
        # no part of what the selection is: with it and without, one selection is one submission.
        reason = chosen.pop("scope_reason", None)
        chosen["locked"] = sorted(set(chosen["locked"]))
        chosen["excluded"] = sorted(set(chosen["excluded"]))
        chosen["retain_percent"] = float(chosen["retain_percent"])
        fingerprint = digest(chosen)
        key_hash = hashlib.sha256(key.encode()).hexdigest()
        with self.lock:
            previous = self.state["keys"].get(key_hash)
            if previous is not None and previous != fingerprint:
                return 409, {"error": "This request key already belongs to another selection"}
            record = self.state["submissions"].get(fingerprint)
            if previous is None and len(self.state["keys"]) >= MAX_REQUEST_KEYS:
                return 429, {"error": "This review's request key limit has been reached; reuse the original request key"}
            if record and record.get("job_id"):
                self.state["keys"][key_hash] = fingerprint
                write_json(self.state_path, self.state)
                code, result = upstream("/api/jobs/" + record["job_id"])
                # The browser Submit protocol expects an accepted response,
                # including replays of an already completed job.
                return (202 if code == 200 else code), result
            if record is None:
                if len(self.state["submissions"]) >= self.max_jobs:
                    return 429, {"error": "This review has reached its job limit; the owner must open another review for a different selection"}
                record = {"owner": session, "key_sha256": key_hash}
                self.state["submissions"][fingerprint] = record
                self.state["keys"][key_hash] = fingerprint
                write_json(self.state_path, self.state)
            # Persist the quota reservation before the request. A lost response
            # retries the exact same private idempotency key, never a new job.
            code, result = upstream("/api/jobs", chosen if reason is None else {**chosen, "scope_reason": reason},
                "public-" + self.state["namespace"] + "-" + fingerprint)
            job_id = str(result.get("job_id", "")) if code < 300 else ""
            accepted = re.fullmatch(r"[a-f0-9]{32}", job_id) is not None
            held = accepted and any(other.get("job_id") == job_id for other in self.state["submissions"].values()
                                    if other is not record)
            if accepted and not held:
                record["job_id"] = job_id
                write_json(self.state_path, self.state)
            elif held or 400 <= code < 500:
                # Another submission's job, or a refusal: this reservation started nothing.
                del self.state["submissions"][fingerprint]
                self.state["keys"] = {key: value for key, value in self.state["keys"].items() if value != fingerprint}
                write_json(self.state_path, self.state)
            return code, result

    def known_job(self, job_id, session=None):
        with self.lock:
            return any(record.get("job_id") == job_id and (session is None or record["owner"] == session)
                       for record in self.state["submissions"].values())


class PublicReviewHandler(BaseHTTPRequestHandler):
    server_version, sys_version = "nanolize", ""

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, *args):
        pass

    def send(self, code, value, cookie=None):
        raw = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8" if isinstance(value, bytes) else "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Robots-Tag", "noindex, nofollow, noarchive")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; font-src data:; img-src data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        if cookie:
            self.send_header("Set-Cookie", COOKIE_NAME + "=" + cookie + "; Secure; HttpOnly; SameSite=Strict; Path=/")
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def error(self, code, message):
        return self.send(code, {"error": message})

    def host_valid(self):
        return self.server.origin and self.headers.get_all("Host", []) == [urlsplit(self.server.origin).netloc]

    def authorized(self, mutation=False):
        if not self.host_valid() or "Authorization" in self.headers:
            return None
        origins = self.headers.get_all("Origin", [])
        if origins != [self.server.origin] and (mutation or origins):
            return None
        return self.server.session(self.headers)

    def do_GET(self):
        if not self.host_valid():
            return self.error(403, "Open the configured public review origin")
        if self.path == "/":
            if self.headers.get_all("Origin", []) not in ([], [self.server.origin]):
                return self.error(403, "Cross-origin review access is not allowed")
            cookie = None if self.server.session(self.headers) else self.server.sign(secrets.token_hex(16))
            return self.send(200, self.server.document, cookie=cookie)
        match = JOB_ROUTE.fullmatch(self.path)
        if self.path != "/api/health" and (not match or match.group(2)):
            return self.error(404, "Route not found")
        if not self.authorized():
            return self.error(401, "Open this public review to establish a browser session")
        if match and not self.server.known_job(match.group(1)):
            return self.error(404, "Job not found in this review")
        self.proxy(self.path)

    def proxy(self, path, body=None):
        try:
            code, result = self.server.upstream(path, body)
            return self.send(code, result)
        except (OSError, ValueError, http.client.HTTPException):
            return self.error(503, "The execution service is unavailable; retry this same selection")

    def do_POST(self):
        match = JOB_ROUTE.fullmatch(self.path)
        if self.path != "/api/jobs" and (not match or not match.group(2)):
            return self.error(404, "Route not found")
        session = self.authorized(mutation=True)
        if not session:
            return self.error(403, "A same-origin browser session is required")
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not lengths[0].isdigit():
            return self.error(400, "One bounded Content-Length is required")
        if len(lengths[0]) > 5 or int(lengths[0]) > MAX_BODY:
            return self.error(413, "Selection exceeds 64 KiB")
        count = int(lengths[0])
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            return self.error(415, "Use application/json")
        try:
            raw = self.rfile.read(count)
            if len(raw) != count:
                raise ValueError("Incomplete selection")
            body = loads_strict(raw)
            if not isinstance(body, dict):
                raise ValueError("Expected an object")
            if body.get("operation_contract_digest") != self.server.contract:
                return self.send(409, {"code": "operation_contract_mismatch", "error": "Reload the review before submitting"})
            if match:
                if set(body) != {"operation_contract_digest"}:
                    raise ValueError("Unexpected job control fields")
                if not self.server.known_job(match.group(1), session):
                    return self.error(403, "Only the browser that submitted this job can control it")
                return self.proxy(self.path, body)
            selection = {key: value for key, value in body.items()
                         if key not in {"operation_contract_digest", "scope_reason"}}
            validate_selection(selection, current=True)
            if "scope_reason" in body:
                from .scope_check import written_reason
                written_reason(body["scope_reason"])  # text that says something, or the request is refused whole
            percent = selection["retain_percent"]
            if (type(percent) not in (int, float) or not 0 <= percent <= 100 or not math.isfinite(percent)
                    or any(not isinstance(value, str) for key in ("locked", "excluded") for value in selection[key])):
                raise ValueError("Invalid budget or capability identifiers")
            if selection["manifest_sha256"] != self.server.manifest_sha256:
                return self.error(409, "Selection manifest changed; reload this review")
            keys = self.headers.get_all("Idempotency-Key", [])
            if (len(keys) != 1 or not 1 <= len(keys[0]) <= 200
                    or any(ord(char) < 33 or ord(char) > 126 for char in keys[0])):
                raise ValueError("One bounded Idempotency-Key is required")
            code, result = self.server.submit(body, keys[0], session)
            return self.send(code, result)
        except (ValueError, TypeError, UnicodeError, KeyError):
            return self.error(400, "Invalid selection; reload the current review")
        except (OSError, http.client.HTTPException):
            return self.error(503, "The execution service is unavailable; retry this same selection")


class PublicReview:
    """Own the gateway and optional tunnel for exactly the review lifetime."""

    def __init__(self, private_server, directory, *, manifest_sha256, origin=None,
                 cloudflared=None, max_jobs=1, port=0):
        self.directory = Path(directory)
        controller = private_server.controller
        self.gateway = PublicReviewServer(private_server.url, private_server.auth_token,
            private_server.document, manifest_sha256=manifest_sha256,
            operation_contract_digest=controller.operation_contract_digest,
            state_path=self.directory / "public-jobs.json", max_jobs=max_jobs, origin=origin, port=port)
        self.origin, self.binary = origin, cloudflared
        self.tunnel, self.thread = None, None
        self.stopped = threading.Event()

    def start(self):
        self.thread = threading.Thread(target=self.gateway.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + STARTUP_TIMEOUT
        try:
            if not self.origin:
                self._tunnel(deadline)
            self.gateway.origin = public_origin(self.origin)
            while time.monotonic() < deadline:
                if self.tunnel and self.tunnel.poll() is not None:
                    raise OSError("Public tunnel exited before the review became reachable")
                if verify_public_review(self.origin, self.gateway.document, self.gateway.contract):
                    write_json(self.directory / "public-process.json", {"worker_pid": os.getpid(),
                        "tunnel_pid": self.tunnel.pid if self.tunnel else None,
                        "gateway_port": self.gateway.server_port, "status": "ready", "url": self.origin + "/"})
                    return {"url": self.origin + "/", "public": True,
                        "provider": "configured_origin" if self.binary is None else "cloudflare_quick_tunnel",
                        "expires_at": None, "lifetime": "review_service", "public_max_jobs": self.gateway.max_jobs}
                self.stopped.wait(.5)
            raise OSError("Public review did not serve its page and live API anonymously over HTTPS; check public_origin forwarding or tunnel connectivity")
        except BaseException:
            self.stop()
            raise

    def _tunnel(self, deadline):
        self.tunnel, lines = start_tunnel(self.binary, self.gateway.url, self.directory / "public-cloudflared.yml")
        write_json(self.directory / "public-process.json", {"worker_pid": os.getpid(),
            "tunnel_pid": self.tunnel.pid, "gateway_port": self.gateway.server_port, "status": "starting"})
        while time.monotonic() < deadline:
            if self.tunnel.poll() is not None:
                raise OSError("cloudflared exited before publishing a review URL")
            try:
                match = _ORIGIN.search(lines.get(timeout=.1))
            except queue.Empty:
                continue
            if match:
                self.origin = match.group()
                return
        raise OSError("cloudflared did not publish a review URL within the startup window")

    def alive(self):
        return not self.stopped.is_set() and (self.tunnel is None or self.tunnel.poll() is None)

    def stop(self):
        self.stopped.set()
        if self.tunnel:
            stop_tunnel(self.tunnel)
        if self.thread:
            self.gateway.shutdown()
            self.thread.join(timeout=3)
        self.gateway.server_close()
        write_json(self.directory / "public-process.json", {"worker_pid": os.getpid(),
            "gateway_port": self.gateway.server_port, "status": "stopped"})
