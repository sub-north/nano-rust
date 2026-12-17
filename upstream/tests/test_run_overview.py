# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run overview: the page a run's link opens, the run page at /detail, and the plan the overview draws (/api/plan)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from nanolize import execution_server, run_dashboard as rd
from nanolize.execution_server import start_execution_review, stop_execution_review
from nanolize.public_view import _read_payload
from nanolize.viewer import write_capability_view

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "nanolize" / "assets"
SECRET = "SECRET-OUTPUT"
PRIVATE = "/private/runner/path"
DIGEST, REPLANNED, CONTRACT = "1" * 64, "3" * 64, "2" * 64
OVERVIEW = ("/run-overview.css", "/run-overview.js", "/run-progress.js", "/run-sky.js",
            "/planner.js", "/progressive-graph.js", "/execution.js", "/understanding-graph.js")
UNAVAILABLE = {"schema_version": 1, "available": False}
BUSY = {"error": "Run state is temporarily unavailable"}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def request(url, headers=None, data=None):
    try:
        response = urlopen(Request(url, data=data, headers=headers or {}), timeout=10)
    except HTTPError as error:
        response = error
    with response:
        return response.status, response.read(), response.headers


# A job's statuses that are its end.
ENDED = {"succeeded", "completed_with_gaps", "failed", "cancelled"}
# What the run page's relay alone answers for a job's status once the job's review is stopping (502: the
# service closes the connection without an answer) and once it has stopped (409, from then on).
REVIEW_GONE = {(502, "The selection service is not reachable"),
               (409, "No serving selection page is linked to this run")}


def job_end(case, ask, state, review_id, job_id, seconds=60):
    """The record of a submitted job once it has ended, read at its status route through the run page.
    ``ask()`` makes one request to the route and gives request()'s answer; it is called every 0.2 s for at
    most ``seconds``. Every answer must be HTTP 200 with a JSON object whose status is a word, with one
    exception.

    The review service stops itself once its jobs are done (it looks every few seconds:
    execution_server.JOB_CHECK_SECONDS), so only after the job's end is saved. A poll that comes after
    that is answered by the relay alone (REVIEW_GONE). The polls nearly always read the job's end first;
    when they did not, a loop that read the status of every answer ended in a KeyError that named no
    answer. So, once the route has named a status, the first such answer of the relay is written to the
    error output, so that a log names it although the test passes, and the job's record is read at once
    as it was saved, with the operation that reads a job without the service: it must be an ended one,
    which is what tells the review's own stop from a relay that lost a review whose job still runs.
    Any other answer fails the test at once with the poll's number, its code and its body, as does a
    request that raises; the deadline fails it with the last record."""
    deadline, asked, named = time.monotonic() + seconds, 0, False
    while True:
        asked += 1
        try:
            code, raw = ask()[:2]
        except Exception as error:
            case.fail("poll %d of the job's status raised %s: %s" % (asked, type(error).__name__, error))
        try:
            record = json.loads(raw)
        except ValueError:
            record = None
        said = "poll %d of the job's status was answered HTTP %d: %s" % (asked, code, raw[:500].decode("utf-8", "replace"))
        if code == 200 and isinstance(record, dict) and isinstance(record.get("status"), str):
            named = True
            if record["status"] in ENDED:
                return record
        else:
            gone = (isinstance(record, dict) and isinstance(record.get("error"), str)
                    and (code, record["error"]) in REVIEW_GONE)
            case.assertTrue(named and gone, said)
            print(case.id() + ": " + said, file=sys.stderr, flush=True)
            record = execution_server.execution_job_status(state, review_id, job_id)
            case.assertIn(record["status"], ENDED, (said, record))
            return record
        case.assertLess(time.monotonic(), deadline, (code, record))
        time.sleep(.2)


def capabilities(files="files"):
    """Three capabilities as a plan lists them (``files``) or as a manifest does (``paths``), with what
    a plan may hold beside their names: signatures, default values, sentences, paths outside the
    repository."""
    return [
        {"id": "app", "label": "App", "parent": None, "required": True, files: [], "own_tokens": 0, "surface": "internal",
         "description": "The whole\nprogram."},
        {"id": "core", "label": "Core\nreading", "parent": "app", "required": True, "surface": "external",
         files: ["core.py", "/etc/passwd", "../outside.py"], "own_tokens": 120, "depends_on": ["app", "bad id!", "core"],
         "interface": ["Public callable pkg.core.Agent.run(self, command='" + PRIVATE + "') -> dict",
                       "Public class pkg.core.Agent (bases: Base)",
                       "Public callable pkg.core.read(path: str='" + PRIVATE + "') -> str",
                       "Public name pkg.core.LIMIT",
                       "Public name pkg.core.Agent._state (an attribute of its instances: a kept check reads it)",
                       "Public callable pkg.core.Agent.run(self) -> dict",
                       "Program src/pkg/__main__.py: command-line options --fast",
                       "Program " + PRIVATE + "/tool.py",
                       "The default is " + PRIVATE + " and the output says " + SECRET + ".", 7]},
        {"id": "extra", "label": "Export", "parent": "app", files: ["extra.py"], "own_tokens": 30, "depends_on": ["core"],
         "interface": ["Public callable pkg.extra.export(rows) -> str"]}]


RELATIONS = {"relations": [{"source": "extra", "target": "core", "kind": "related", "counts": {"imports": 2}, "evidence": SECRET},
                           {"source": "extra", "target": "core", "kind": "related"},
                           {"source": "extra", "target": "gone", "kind": "related"}, "bad"]}
CHECKS = [{"name": "core-tests", "argv": [PRIVATE], "capabilities": ["core"]}]
# What /api/plan gives of them: labels, counts and names.
SHOWN = [
    {"id": "app", "label": "App", "parent": None, "description": "The whole program.", "required": True, "surface": "internal",
     "depends_on": [], "files": 0, "tokens": 0, "interface": [], "interface_total": 0},
    {"id": "core", "label": "Core reading", "parent": "app", "description": None, "required": True, "surface": "external",
     "depends_on": ["app"], "files": 1, "tokens": 120,
     "interface": ["Agent.run", "Agent", "read", "LIMIT", "Agent._state", "pkg/__main__.py"], "interface_total": 6},
    {"id": "extra", "label": "Export", "parent": "app", "description": None, "required": False, "surface": None,
     "depends_on": ["core"], "files": 1, "tokens": 30, "interface": ["export"], "interface_total": 1}]
LINKS = [{"source": "extra", "target": "core", "kind": "related"}]
# What a review's answer carries of what the selection page reads to hold Submit back and to show its notes
# (run_dashboard._review_reads), for the plan of review_payload(): a block without a status, one check, no note.
READS = {"understanding": {"schema_version": None, "provider": None, "review_status": None}, "checks": 1, "scope_check": None,
         "notes": [], "notes_total": 0, "protected_files": 0, "complete": None}


def review_payload(**changes):
    """What a review's page holds (viewer.write_capability_view): the plan it shows and its routing."""
    return {"schema_version": 1, "plan": {
        "schema_version": 1, "operation": "capability_plan", "name": "Tiny plan", "mode": "rewrite", "scope_policy": "explicit",
        "manifest_sha256": DIGEST, "retain_percent": 50, "locked": [], "excluded": ["extra"], "capabilities": capabilities(),
        "understanding": RELATIONS, "manifest": {"checks": CHECKS}, "inventory": {"core.py": {"lines": 3}}, "root": PRIVATE,
        **changes}, "execution": {"mode": "api", "submit_url": "/api/jobs", "operation_contract_digest": CONTRACT,
                                  "review_id": "a" * 32}}


class RunOverviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()
        (self.root / "core.py").write_text("def answer():\n    x=42\n    return x\n")
        (self.root / "extra.py").write_text("def optional():\n    return True\n" + "# optional\n" * 30)
        (self.root / "test_core.py").write_text("from core import answer\nassert answer()==42\n")
        for argv in [["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]]:
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.state = self.base / "state"
        rd._CACHE.clear()

    def start(self, **options):
        """A run with its page: the receipt, the page's bare address and the cookie its link gives."""
        receipt = rd.start_run_dashboard(self.root, self.state, **options)
        self.addCleanup(rd.stop_run_dashboard, self.state, receipt["run_id"])
        status, _, headers = request(receipt["url"])
        self.assertEqual(status, 200)
        return receipt, receipt["url"].partition("/?key=")[0], {"Cookie": headers["Set-Cookie"].split(";", 1)[0]}

    def serve(self, run_id):
        """The run's page served by this process, where a test changes a bound: its address and cookie."""
        server = rd.DashboardServer(self.state, run_id, control_token="unused")
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.url, {"Cookie": server.cookie_name + "=" + server.cookie_token}

    def link(self, run_id, payload=None, status="ready"):
        """A started review linked to the run, with the record of its plan when ``payload`` is one."""
        review_id = uuid.uuid4().hex
        review = self.state / "reviews" / review_id
        save(review / "owner.json", {"execution_state_root": str((self.state / "jobs").resolve()), "owner_profile": "owner"})
        save(review / "receipt.json", {"status": status, "url": "http://127.0.0.1:9"})
        if payload is not None:
            save(review / rd.REVIEW_PLAN, payload)
        rd.record_run_progress(self.state, run_id, "scope", "active", review_id=review_id)
        return review_id, review

    def job(self, **config):
        """A job of the linked review's owner, submitted after the review started."""
        job = self.state / "jobs" / "jobs" / uuid.uuid4().hex
        save(job / "config.json", {
            "owner_profile": "owner", "created_epoch": time.time() + 5, "runner_argv": [PRIVATE], "mode": "rewrite",
            "scope_policy": "explicit", "retain_percent": 50, "operation_contract_digest": CONTRACT,
            "selection": {"schema_version": 3, "manifest_sha256": DIGEST, "retain_percent": 40.0, "locked": ["core"],
                          "excluded": ["extra"]},
            # A manifest maps paths and counts no tokens.
            "manifest": {"name": "Tiny manifest", "checks": CHECKS, "understanding": RELATIONS, "capabilities": [
                {key: value for key, value in item.items() if key != "own_tokens"} for item in capabilities("paths")]},
            **config})
        return job

    def test_the_link_opens_the_overview_and_the_run_page_is_at_detail(self):
        receipt, url, cookie = self.start(title="Tiny project", language="zh-CN")
        key = receipt["url"].partition("/?key=")[2]
        pages = {"/": "run-overview.html", "/detail": "run-dashboard.html"}
        for route, name in pages.items():
            with self.subTest(route=route):
                status, body, headers = request(url + route, cookie)
                self.assertEqual(status, 200)
                self.assertTrue(headers["Content-Type"].startswith("text/html"))
                # The page as it is packaged, in the run's language.
                self.assertEqual(body, (ASSETS / name).read_bytes().replace(b'<html lang="en">', b'<html lang="zh-CN">', 1))
                self.assertEqual(headers["Content-Security-Policy"], rd.PAGE_POLICY)
                self.assertIn("script-src 'self'", headers["Content-Security-Policy"])
                self.assertNotIn("unsafe-inline", headers["Content-Security-Policy"])
                # Each is the page for who holds the run's key or its cookie, and gives the cookie.
                status, _, headers = request(url + route + "?key=" + key)
                self.assertEqual((status, headers["Set-Cookie"].split(";", 1)[0]), (200, cookie["Cookie"]))
                for refused in (route, route + "?key=" + key[:-1] + "x", route + "?key=" + key + "&key=" + key):
                    status, body, headers = request(url + refused)
                    self.assertEqual((status, headers["Set-Cookie"]), (403, None), refused)
                    self.assertIn(b"the link nanolize gave", body)
        self.assertIn(b'<html lang="zh-CN">', request(url + "/detail", cookie)[1])
        self.assertIn(b'<script src="/run-dashboard.js"></script>', request(url + "/detail", cookie)[1])
        for route in ("/detail/", "/details", "/overview", "/run-overview.html", "/run-dashboard.html"):
            self.assertEqual(request(url + route, cookie)[0], 404, route)
        self.assertEqual(request(url + "/detail", {**cookie, "Host": "attacker.example"})[0], 403)

    def test_the_overview_page_holds_what_its_policy_and_its_server_need(self):
        page = (ASSETS / "run-overview.html").read_text(encoding="utf-8")
        # The server sets the run's language in place of this tag (DashboardHandler._page).
        self.assertEqual(page.count('<html lang="en">'), 1)
        # The policy lets in the run's own files and nothing written into the page.
        loaded = re.findall(r'<script\b[^>]*\bsrc="([^"]*)"', page) + re.findall(r'<link\b[^>]*\bhref="([^"]*)"', page)
        loaded = [address for address in loaded if not address.startswith("data:")]  # an icon the page holds itself
        self.assertTrue(loaded)
        for address in loaded:
            self.assertIn(address, rd._ASSETS, "the page loads a file its server does not serve")
        self.assertEqual(re.findall(r"<script\b(?![^>]*\bsrc=)[^>]*>", page), [], "a script written into the page does not run")
        self.assertNotRegex(page, r"<style\b|\sstyle\s*=|\son[a-z]+\s*=")

    def test_every_file_of_the_overview_is_served_and_packaged(self):
        _, url, _ = self.start()
        for route in OVERVIEW:
            with self.subTest(route=route):
                status, body, headers = request(url + route)  # a page's own files hold no data of a run and stay open
                self.assertEqual(status, 200)
                self.assertEqual(body, (ASSETS / route[1:]).read_bytes())
                kind = "text/css; charset=utf-8" if route.endswith(".css") else "text/javascript; charset=utf-8"
                self.assertEqual((headers["Content-Type"], headers["X-Content-Type-Options"]), (kind, "nosniff"))
                self.assertEqual(headers["Content-Security-Policy"], rd.PAGE_POLICY)
                self.assertEqual(request(url + route, {"Host": "attacker.example"})[0], 403)
        # The built wheel is checked for the overview's own files.
        sys.path.insert(0, str(ROOT / "scripts"))
        self.addCleanup(sys.path.remove, str(ROOT / "scripts"))
        import distribution_probe
        self.assertLessEqual({"run-overview.html", "run-overview.css", "run-overview.js", "run-progress.js", "run-sky.js"},
                             distribution_probe.EXPECTED_ASSETS)

    def test_the_plan_is_for_who_opened_the_link_and_there_is_none_before_a_review(self):
        receipt, url, cookie = self.start()
        self.assertEqual(request(url + "/api/plan")[0], 401)  # whoever only reaches the port is told nothing
        self.assertEqual(request(url + "/api/plan", {"Cookie": cookie["Cookie"].split("=")[0] + "=guessed"})[0], 401)
        self.assertEqual(request(url + "/api/plan", {**cookie, "Host": "attacker.example"})[0], 403)
        status, body, headers = request(url + "/api/plan", cookie)
        self.assertEqual((status, json.loads(body)), (200, UNAVAILABLE))
        self.assertTrue(headers["Content-Type"].startswith("application/json"))
        # A review that serves its API alone has no page and saves no plan: none until its job exists.
        self.link(receipt["run_id"])
        self.assertEqual(json.loads(request(url + "/api/plan", cookie)[1]), UNAVAILABLE)

    def test_a_reviews_plan_is_given_in_labels_counts_and_names(self):
        receipt, url, cookie = self.start(title="Tiny project")
        review_id, review = self.link(receipt["run_id"], review_payload())
        status, body, _ = request(url + "/api/plan", cookie)
        self.assertEqual(status, 200)
        expected = {"schema_version": 1, "available": True, "phase": "review", "project": "Tiny project",
                    "capabilities": SHOWN, "relations": LINKS, "manifest_sha256": DIGEST, "retain_percent": 50,
                    "mode": "rewrite", "scope_policy": "explicit", "locked": [], "excluded": ["extra"],
                    "operation_contract_digest": CONTRACT, "review_id": review_id, "submit_url": "/api/jobs", "review": READS,
                    "truncated": False}
        self.assertEqual(json.loads(body), expected)
        self.assertEqual(list(json.loads(body)), list(expected))
        # Never a command, an output, a signature, a default value or a path outside the repository.
        for private in (SECRET, PRIVATE, "/etc/passwd", "../", "argv", "command", "bases", "self", "evidence", str(self.state),
                        str(self.root)):
            self.assertNotIn(private, body.decode())
        # A submission is relayed to a review that serves; one that stopped takes none.
        save(review / "receipt.json", {"status": "stopped", "url": "http://127.0.0.1:9"})
        self.assertEqual(json.loads(request(url + "/api/plan", cookie)[1]), {**expected, "submit_url": None})
        self.assertEqual(rd.run_plan(self.state, receipt["run_id"]), {**expected, "submit_url": None})

    def test_a_reviews_answer_carries_what_the_selection_page_gates_and_notes_by(self):
        """The overview page holds Submit back and counts the notes before it with the selection
        page's own functions (understanding-graph.js): the answer carries what those read, decides
        nothing, and names no command, finding or path."""
        receipt, url, cookie = self.start()
        counts = {"kept_uses_removed": {"pairs": 2, "sites": 5, "guarded_pairs": 1}, "init_imports_removed_module": {"imports": 0},
                  "init_reexports_removed": {"pairs": 0}, "runs_at_import": {"imports": 1, "calls": 2, "with_registrations": 1},
                  "undeclared_dependencies": {"pairs": 0}, "interface_gaps": {"symbols": 0, "capabilities": 0},
                  "hints": {"pairs": 3, "pairs_without_fact": 1}, "unreachable_resources": {"files": 0, "named": 0, "named_by_name": 0},
                  "readiness": {"status": "not_run"}, "bind_missing": {"holds": False}}
        block = {"schema_version": 2, "provider": "nanolize", "review_status": "owner_reviewed", "tool": {"version": SECRET},
                 "relations": RELATIONS["relations"], "nodes": [{"capability_id": "core", "files": 1}]}
        long = "A long note. " * 60
        _, review = self.link(receipt["run_id"], review_payload(
            understanding=block, manifest={"checks": CHECKS + [{"name": "more", "argv": [PRIVATE]}]}, complete=False,
            protected_files=["loose.py", "other.py"], warnings=["One file\ncould not be measured.", 7, ""],
            limitations=["Performance claim speed: bench.py.", long],
            scope_check={"operation": "scope_check", "mode": "block", "index": "read", "counts": counts,
                         "findings": {"kept_uses_removed": [{"source": PRIVATE, "target": SECRET}]}, "without_index": {"missing": [], "reduced": ["hints"]}}))
        status, body, _ = request(url + "/api/plan", cookie)
        reads = json.loads(body)["review"]
        self.assertEqual(status, 200)
        self.assertEqual(list(reads), list(READS))
        self.assertEqual(reads["understanding"], {"schema_version": 2, "provider": "nanolize", "review_status": "owner_reviewed"})
        self.assertEqual((reads["checks"], reads["protected_files"], reads["complete"]), (2, 2, False))
        self.assertEqual(reads["notes"], ["One file could not be measured.", "Performance claim speed: bench.py.",
                                          " ".join(long.split())[:rd.MAX_PLAN_NOTE]])
        self.assertEqual(reads["notes_total"], 3)
        # The scope check in classes and counts, as the public view whitelists it: the switch, the counts, no finding.
        shown = reads["scope_check"]
        self.assertEqual((shown["operation"], shown["mode"], shown["status"], shown["index"]), ("scope_check", "block", "checked", "read"))
        self.assertEqual(shown["classes"]["kept_uses_removed"]["pairs"], 2)
        self.assertEqual(shown["classes"]["kept_uses_removed"]["guarded_pairs"], 1)
        self.assertEqual((shown["without_index"], shown["blocking"]), ({"missing": [], "reduced": ["hints"]}, ["kept_uses_removed"]))
        self.assertNotIn("findings", shown)
        for private in (SECRET, PRIVATE, "argv", "evidence", "loose.py", str(self.state), str(self.root)):
            self.assertNotIn(private, body.decode())
        # The block is read where the selection page reads it: the plan's, or its manifest's.
        save(review / rd.REVIEW_PLAN, review_payload(understanding=None, manifest={"understanding": {"schema_version": 1, "provider": "graphify"}}))
        reads = rd.run_plan(self.state, receipt["run_id"])["review"]
        self.assertEqual((reads["understanding"], reads["checks"]), ({"schema_version": 1, "provider": "graphify", "review_status": None}, 0))
        # No block, a block that is no object, and notes beyond the bound.
        many = ["Note %d." % number for number in range(rd.MAX_PLAN_NOTES + 5)]
        for held in (None, [1], "x"):
            save(review / rd.REVIEW_PLAN, review_payload(understanding=held, manifest={}, limitations=many, warnings="x", scope_check="x"))
            reads = rd.run_plan(self.state, receipt["run_id"])["review"]
            self.assertEqual((reads["understanding"], reads["checks"], reads["scope_check"]), (None, 0, None), held)
            self.assertEqual((reads["notes"], reads["notes_total"]), (many[:rd.MAX_PLAN_NOTES], len(many)))
        # A check that cannot be shown is told as one that could not be made, never passed on as it is.
        save(review / rd.REVIEW_PLAN, review_payload(scope_check={"operation": "scope_check", "index": "read", "counts": {"hints": SECRET}}))
        self.assertEqual(rd.run_plan(self.state, receipt["run_id"])["review"]["scope_check"],
                         {"schema_version": 1, "operation": "scope_check", "status": "unavailable"})
        # Once a job exists there is no Submit to gate: its answer has none of this.
        self.job()
        answer = rd.run_plan(self.state, receipt["run_id"])
        self.assertEqual((answer["phase"], answer["review"]), ("job", None))

    def test_the_overview_reads_the_gate_with_the_selection_pages_own_script(self):
        """The page loads understanding-graph.js before its own script, and its server serves it."""
        page = (ASSETS / "run-overview.html").read_text(encoding="utf-8")
        scripts = re.findall(r'<script src="([^"]+)"></script>', page)
        self.assertIn("/understanding-graph.js", scripts)
        self.assertLess(scripts.index("/understanding-graph.js"), scripts.index("/run-overview.js"))
        self.assertEqual(rd._ASSETS["/understanding-graph.js"], ("understanding-graph.js", "text/javascript; charset=utf-8"))
        # What the answer carries is what submitGate and scopeCheck read, by these names.
        script = (ASSETS / "understanding-graph.js").read_text(encoding="utf-8")
        for read in ("understanding.schema_version", "understanding.provider", "understanding.review_status", "manifest?.checks",
                     "plan.scope_check", "raw.classes", "raw.without_index"):
            self.assertIn(read, script, read)

    def test_a_review_started_by_an_earlier_version_is_read_from_its_page(self):
        receipt, _, _ = self.start()
        payload = review_payload()
        review_id, review = self.link(receipt["run_id"], payload)
        saved = rd.run_plan(self.state, receipt["run_id"], serving=True)
        (review / rd.REVIEW_PLAN).unlink()
        self.assertEqual(rd.run_plan(self.state, receipt["run_id"]), UNAVAILABLE)
        write_capability_view(payload["plan"], review / "review.html", execution=payload["execution"])
        self.assertEqual(rd.run_plan(self.state, receipt["run_id"], serving=True), saved)
        self.assertEqual((saved["capabilities"], saved["operation_contract_digest"]), (SHOWN, CONTRACT))
        # The record is read where there is one: the page is not taken apart for it.
        save(review / rd.REVIEW_PLAN, review_payload(name="Tiny plan", excluded=[]))
        with unittest.mock.patch("nanolize.public_view._read_payload", side_effect=AssertionError("the page was read")):
            self.assertEqual(rd.run_plan(self.state, receipt["run_id"])["excluded"], [])

    def test_a_jobs_plan_takes_the_reviews_place_and_keeps_the_selection_it_was_submitted_with(self):
        receipt, url, cookie = self.start(title="Tiny project")
        review_id, review = self.link(receipt["run_id"], review_payload())
        before = rd.run_plan(self.state, receipt["run_id"], serving=True)
        job = self.job()
        # Submitted and not planned yet: the review's plan, with the selection the job was submitted with
        # and without what gates a Submit, which is behind it.
        self.assertEqual(before["review"], READS)
        submitted = {**before, "phase": "job", "retain_percent": 40.0, "locked": ["core"], "excluded": ["extra"], "submit_url": None,
                     "review": None}
        self.assertEqual(rd.run_plan(self.state, receipt["run_id"], serving=True), submitted)
        # Without a plan of the review (it serves its API alone), the manifest the job was submitted with:
        # the same capabilities and names, with the paths a manifest maps and no token count.
        (review / rd.REVIEW_PLAN).unlink()
        manifest = rd.run_plan(self.state, receipt["run_id"])
        self.assertEqual(manifest, {**submitted, "capabilities": [{**item, "tokens": None} for item in SHOWN]})
        # The plan the job froze: its own descriptions and digest of the contract. The digest of the manifest
        # stays the one the selection was made over, though the job plans a manifest that has changed since.
        frozen = capabilities()
        frozen[2]["description"] = "Export rows as text."
        save(job / "plan.json", {**review_payload()["plan"], "capabilities": frozen, "manifest_sha256": REPLANNED,
                                 "operation_contract_digest": "4" * 64, "locked": [], "excluded": [], "root": PRIVATE})
        status, body, _ = request(url + "/api/plan", cookie)
        shown = [dict(item) for item in SHOWN]
        shown[2]["description"] = "Export rows as text."
        self.assertEqual((status, json.loads(body)), (200, {**submitted, "capabilities": shown,
                                                            "operation_contract_digest": "4" * 64}))
        for private in (SECRET, PRIVATE, "/etc/passwd", "../", "argv", "command", str(self.state)):
            self.assertNotIn(private, body.decode())
        # A job submitted without the lists (an older record) is shown with the plan's own.
        save(job / "config.json", {**json.loads((job / "config.json").read_text()), "selection": {}})
        older = rd.run_plan(self.state, receipt["run_id"])
        self.assertEqual((older["locked"], older["excluded"], older["manifest_sha256"], older["retain_percent"]),
                         ([], [], REPLANNED, 50))

    def test_a_record_that_cannot_be_read_answers_503_and_the_page_stands(self):
        receipt, url, cookie = self.start()
        review_id, review = self.link(receipt["run_id"], review_payload())
        record = review / rd.REVIEW_PLAN
        good = record.read_text()

        def unavailable(rest=200):
            status, body, headers = request(url + "/api/plan", cookie)
            self.assertEqual((status, json.loads(body)), (503, BUSY))
            self.assertNotIn(str(self.state), body.decode())
            self.assertEqual(request(url + "/api/run", cookie)[0], rest)  # the rest of the page is served

        record.write_text("{not json")
        unavailable()
        record.write_text(json.dumps(["a", "list"]))
        unavailable()
        record.unlink()
        record.symlink_to(save(self.base / "elsewhere.json", review_payload()))
        unavailable()
        record.unlink()
        (review / "review.html").write_text("<!doctype html><title>not a view</title>")
        unavailable()
        (review / "review.html").unlink()
        # A record over its bound is not read: the page that serves it says the same.
        record.write_text(good)
        local, own = self.serve(receipt["run_id"])
        with unittest.mock.patch.object(rd, "MAX_REVIEW_PLAN", len(good.encode()) - 1):
            with self.assertRaises(rd.RecordTooLarge):
                rd.run_plan(self.state, receipt["run_id"])
            status, body, _ = request(local + "/api/plan", own)
            self.assertEqual((status, json.loads(body)), (503, BUSY))
        # It is read again once it can be: nothing is kept of a failed read.
        self.assertEqual(json.loads(request(url + "/api/plan", cookie)[1])["capabilities"], SHOWN)
        self.assertEqual(json.loads(request(local + "/api/plan", own)[1])["capabilities"], SHOWN)
        # So for the plan of a job, which the whole page reads.
        job = self.job()
        (job / "plan.json").write_text("{not json")
        unavailable(rest=503)
        save(job / "plan.json", {"capabilities": "not a list"})
        self.assertEqual(json.loads(request(url + "/api/plan", cookie)[1])["phase"], "job")  # the review's plan stands in

    def test_a_plan_beyond_the_bounds_is_cut_and_says_so(self):
        long = lambda number: "c%04d-" % number + "x" * 154  # an id as long as one may be
        names = ["Public callable pkg.module.Thing%d.method_%d(self)" % (number, number) for number in range(60)]
        whole = {"capabilities": [{"id": "c%d" % number, "label": "C", "interface": names} for number in range(100)]}
        shape = rd._plan_shape(whole)
        self.assertEqual((len(shape["capabilities"]), shape["truncated"]), (100, False))
        # Names are drawn, not chosen from: a capability says how many it has beside the ones it gives.
        self.assertEqual({(len(item["interface"]), item["interface_total"]) for item in shape["capabilities"]}, {(40, 60)})
        self.assertEqual(shape["capabilities"][0]["interface"][:2], ["Thing0.method_0", "Thing1.method_1"])
        many = {"capabilities": [{"id": long(number), "label": "L" * 500, "description": "d" * 5000, "interface": names,
                                  "parent": long(0) if number else None, "files": ["f.py"] * 3,
                                  "depends_on": [long(other) for other in range(150) if other != number]}
                                 for number in range(520)],
                "understanding": {"relations": [{"source": long(a), "target": long(b), "kind": "related"}
                                                for a in range(50) for b in range(50) if a != b]}}
        shape = rd._plan_shape(many)
        self.assertTrue(shape["truncated"])
        self.assertEqual((len(shape["capabilities"]), len(shape["relations"])), (rd.MAX_PLAN_NODES, rd.MAX_PLAN_RELATIONS))
        self.assertEqual({(len(item["interface"]), item["interface_total"]) for item in shape["capabilities"]}, {(8, 60)})
        self.assertEqual(sum(len(item["interface"]) for item in shape["capabilities"]), rd.MAX_PLAN_NAMES_TOTAL)
        self.assertEqual(max(len(item["depends_on"]) for item in shape["capabilities"]), 100)
        self.assertEqual(sum(len(item["depends_on"]) for item in shape["capabilities"]), rd.MAX_PLAN_EDGES)
        self.assertEqual({(len(item["label"]), len(item["description"]), item["files"]) for item in shape["capabilities"]},
                         {(120, 400, 3)})
        self.assertLess(len(json.dumps(shape)), 3 * 1024 * 1024)
        # What a selection's rules walk is whole or flagged: no parent and no dependency the answer does not hold.
        known = {item["id"] for item in shape["capabilities"]}
        for item in shape["capabilities"]:
            self.assertLessEqual({item["parent"], *item["depends_on"]} - {None}, known)
        dangling = rd._plan_shape({"capabilities": [{"id": "a", "parent": "gone", "depends_on": ["a", "b", "b", "gone"]},
                                                    {"id": "b", "parent": "b"}, {"id": "a", "label": "again"}, "bad", {"id": 5}]})
        self.assertEqual([(item["id"], item["label"], item["parent"], item["depends_on"]) for item in dangling["capabilities"]],
                         [("a", "a", None, ["b"]), ("b", "b", None, [])])
        self.assertTrue(dangling["truncated"])

    def test_a_malformed_plan_still_yields_an_answer(self):
        self.assertIsNone(rd._plan_shape(None))
        self.assertIsNone(rd._plan_shape({"capabilities": "many"}))
        self.assertIsNone(rd._plan_shape({"capabilities": [{"label": "no id"}, "bad"]}))
        shape = rd._plan_shape({"capabilities": [{"id": "a", "label": 5, "parent": 7, "files": 5, "depends_on": "b", "interface": "x",
                                                  "own_tokens": -1, "required": "yes", "surface": "public", "description": ["d"]}],
                                "understanding": {"relations": "none"}, "retain_percent": float("nan"), "mode": ["rewrite"],
                                "manifest_sha256": "short", "locked": "a", "excluded": [5, "a"],
                                "operation_contract_digest": None, "name": 3})
        self.assertEqual(shape, {
            "project": None, "capabilities": [{"id": "a", "label": "a", "parent": None, "description": None, "required": False,
                                               "surface": None, "depends_on": [], "files": 0, "tokens": None, "interface": [],
                                               "interface_total": 0}],
            "relations": [], "manifest_sha256": None, "retain_percent": None, "mode": None, "scope_policy": None, "locked": [],
            "excluded": ["a"], "operation_contract_digest": None, "truncated": False})
        json.dumps(shape, allow_nan=False)
        self.assertEqual(rd._interface_names([
            "Public callable minisweagent.Agent.run(self, task: str='') -> dict", "Public class minisweagent.agents.InteractiveAgent",
            "Public callable minisweagent.agents.get_agent(model) -> Agent", "Public name minisweagent.models.GLOBAL_STATS._cost",
            "Public name minisweagent.__version__", "Public callable pkg._Private.method(self)", "Public name x",
            "Program src/minisweagent/run/mini.py", "Program /usr/bin/tool", "Program ../outside.py", "Public  callable a.b",
            "public callable a.b", "Importing minisweagent creates the global config directory.",
            "Public callable pkg." + "n" * 100 + "()", None]),
            ["Agent.run", "InteractiveAgent", "get_agent", "GLOBAL_STATS._cost", "__version__", "_Private.method", "x", "mini.py"])


class ReviewPlanTests(unittest.TestCase):
    """A real review and its job, seen through the run's page."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()
        (self.root / "core.py").write_text("def answer():\n    x=42\n    return x\n")
        (self.root / "extra.py").write_text("def optional():\n    return True\n" + "# optional\n" * 30)
        (self.root / "test_core.py").write_text("from core import answer\nassert answer()==42\n")
        for argv in [["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]]:
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.state = self.base / "state"

    def test_a_review_saves_its_plan_and_the_overview_submits_with_what_the_plan_gives(self):
        manifest = {"schema_version": 1, "name": "Tiny review", "goal": "Preserve answer", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["core.py"], "description": "Answers."},
            {"id": "extra", "label": "Extra", "paths": ["extra.py"]}], "checks": [
            {"name": "answer", "argv": [sys.executable, "-B", "test_core.py"], "capabilities": ["core"],
             "inputs": ["test_core.py"], "compare": "output"}]}
        manifest_path = self.base / "manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        runner = self.base / "runner.py"
        runner.write_text("from pathlib import Path\nimport sys\nsys.stdin.read()\n"
                          "Path(sys.argv[1], 'core.py').write_text('def answer():\\n    return 42\\n')\n")
        receipt = rd.start_run_dashboard(self.root, self.state, title="Tiny project")
        self.addCleanup(rd.stop_run_dashboard, self.state, receipt["run_id"])
        url = receipt["url"].partition("/?key=")[0]
        cookie = {"Cookie": request(receipt["url"])[2]["Set-Cookie"].split(";", 1)[0]}
        review = start_execution_review(self.root, manifest_path, self.state, runner_argv=[sys.executable, str(runner), "{worktree}"],
                                        allow_execution=True, strategy="fixed", public=False)
        self.addCleanup(stop_execution_review, self.state, review["review_id"])
        rd.record_run_progress(self.state, receipt["run_id"], "scope", "active", review_id=review["review_id"])
        # The review saved, beside its page, what the page holds: the run's page reads that record.
        directory = self.state / "reviews" / review["review_id"]
        self.assertEqual(execution_server.PLAN_RECORD, rd.REVIEW_PLAN)
        record, held = json.loads((directory / rd.REVIEW_PLAN).read_text()), _read_payload(directory / "review.html")
        self.assertEqual((record["plan"], record["execution"]), (held["plan"], held["execution"]))
        plan = json.loads(request(url + "/api/plan", cookie)[1])
        self.assertEqual((plan["phase"], plan["project"], plan["review_id"], plan["submit_url"], plan["truncated"]),
                         ("review", "Tiny project", review["review_id"], "/api/jobs", False))
        # What the selection page of this review gates and notes by, read from the plan the review saved.
        self.assertEqual(list(plan["review"]), list(READS))
        self.assertEqual(plan["review"]["checks"], len(record["plan"]["manifest"]["checks"]))
        self.assertEqual(plan["review"]["notes_total"], len(record["plan"].get("warnings", []) + record["plan"].get("limitations", [])))
        self.assertEqual([(item["id"], item["label"], item["required"], item["files"], item["description"])
                          for item in plan["capabilities"]],
                         [("core", "Core", True, 1, "Answers."), ("extra", "Extra", False, 1, None)])
        self.assertEqual((plan["manifest_sha256"], plan["operation_contract_digest"], plan["mode"], plan["scope_policy"]),
                         (held["plan"]["manifest_sha256"], held["execution"]["operation_contract_digest"], "rewrite", "explicit"))
        # The page's own Submit: the selection, the contract and the route are what the plan gave.
        selection = {"schema_version": 3, "manifest_sha256": plan["manifest_sha256"], "retain_percent": plan["retain_percent"],
                     "locked": [], "excluded": ["extra"], "operation_contract_digest": plan["operation_contract_digest"]}
        status, raw, _ = request(url + plan["submit_url"], {**cookie, "Content-Type": "application/json", "Origin": url,
                                                            "Idempotency-Key": "overview-1234567890"}, json.dumps(selection).encode())
        self.assertEqual(status, 202, raw)
        job = json.loads(raw)
        job_end(self, lambda: request(url + job["status_url"], {**cookie, "Origin": url}), self.state,
                review["review_id"], job["job_id"])
        # The job's plan from then on: the same capabilities, the selection as submitted, no route to submit at.
        status, body, _ = request(url + "/api/plan", cookie)
        after = json.loads(body)
        self.assertEqual((status, after["phase"], after["submit_url"], after["excluded"], after["locked"]),
                         (200, "job", None, ["extra"], []))
        self.assertEqual((after["manifest_sha256"], after["operation_contract_digest"], after["retain_percent"]),
                         (plan["manifest_sha256"], plan["operation_contract_digest"], plan["retain_percent"]))
        self.assertEqual([(item["id"], item["label"], item["files"]) for item in after["capabilities"]],
                         [("core", "Core", 1), ("extra", "Extra", 1)])
        for private in (str(self.root), str(runner), str(self.state), "argv", sys.executable):
            self.assertNotIn(private, body.decode())


if __name__ == "__main__":
    unittest.main()
