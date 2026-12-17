# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Submitting a prepared review without its page (submit_execution_review, nanolize review-submit).

Before: a job started only when a person pressed Submit & start on the review page; neither the
CLI nor the MCP tools could submit, so a run nobody attends had to call nanolize's internals.
The owner's submission goes to the running review service over its private control channel and
from there the way the page's Submit goes. Jobs run the stand-in runner of the execution tests;
no model is called and nothing leaves loopback.

Safety recheck (F17): the control token alone started a job, and an agent that calls the tool
supplies allow_execution itself. A submission without the page now names the review's submit
code, which the review gives once, when it starts: to the terminal, or in the receipt of a
review its owner started for an unattended run.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
import threading
import time
import unittest
import urllib.request
from types import SimpleNamespace
from unittest.mock import Mock, patch

from nanolize import execution_server, mcp_server, public_review
from nanolize.capabilities import plan_capabilities
from nanolize.cli import main
from nanolize.execution import ExecutionController
from nanolize.records import digest
from nanolize.execution_server import (CODE_ALPHABET, CODE_ATTEMPTS, ReviewServer, _code_digest, _owner_selection,
                                       execution_job_status, execution_review_status, new_submit_code,
                                       start_execution_review, stop_execution_review, submit_execution_review)
import test_execution_server as fixtures
import test_review_stop as records

ENDED = {"succeeded", "completed_with_gaps", "delivered_with_failures", "failed", "cancelled"}
CODE = "ABCD-EFGH-JKLM"  # the submit code of the reviews these tests serve
KEPT = {"salt": "5a" * 16, "sha256": _code_digest("5a" * 16, CODE)}  # what such a review keeps of it


class Fixture(unittest.TestCase):
    """The tiny repository, manifest, stand-in runner and controller of the execution server tests."""

    def setUp(self):
        fixtures.ReviewHTTPTests.setUp(self)
        # What the page sends when Submit is pressed on the review as it opens.
        self.page = {key: value for key, value in self.selection.items() if key != "operation_contract_digest"}
        self.page.update(retain_percent=50.0)

    def serve(self, server):
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def review(self, controller=None, **options):
        return self.serve(ReviewServer(controller or self.controller, auth_token=self.secret,
                                       document=b"<html>Review</html>", **{"submit": KEPT, **options}))

    def post(self, server, path, body, **headers):
        """One POST to a loopback service: its status and JSON answer."""
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)
        raw = body if isinstance(body, str) else json.dumps(body)
        try:
            connection.request("POST", path, body=raw, headers={"Content-Type": "application/json", **headers})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def control(self, server, choice, token=None, code=CODE, **headers):
        """The owner's submission as submit_execution_review sends it: the choice with the review's
        submit code (``code``; None sends none). A body given as text goes as it is."""
        if isinstance(choice, dict) and code is not None:
            choice = {**choice, "submit_code": code}
        return self.post(server, "/_control/submit", choice,
                         Authorization="Bearer " + (token or server.control_token), **headers)

    def submit_page(self, server, key, **changed):
        """The page's Submit: the selection as the page sends it, under a request key of its own."""
        return self.post(server, "/api/jobs", {**self.selection, **changed}, Authorization="Bearer " + self.secret,
                         **{"Idempotency-Key": key})

    def saved(self, job_id, selection, **fields):
        """A finished job in the state root, with its selection as the controller saves one."""
        fixtures.ReviewHTTPTests.job(self, job_id, **fields)
        path = self.state / "jobs" / "jobs" / job_id / "config.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "selection": {
            "schema_version": 3, "manifest_sha256": selection["manifest_sha256"],
            "retain_percent": float(selection["retain_percent"]), "locked": sorted(selection["locked"]),
            "excluded": sorted(selection["excluded"])}}))

    def jobs(self):
        directory = self.state / "jobs" / "jobs"
        return sorted(path.name for path in directory.iterdir()) if directory.is_dir() else []

    def finish(self, job_id):
        deadline = time.monotonic() + 120
        record = self.controller.status(job_id)
        while record["status"] not in ENDED and time.monotonic() < deadline:
            time.sleep(.1)
            record = self.controller.status(job_id)
        return record

    def accepting(self):
        """A stand-in for the controller's submit: it accepts every selection as a finished job, saved
        with its selection, and keeps what it was given, so a test of the routes runs no worker."""
        calls = []

        def submit(selection, key, operation_contract_digest=None):
            known = [job for seen, job in calls if seen == key]
            job_id = known[0] if known else format(len(calls) + 1, "032x")
            if not known:
                self.saved(job_id, selection)
            calls.append((key, job_id))
            submit.selections.append(dict(selection))
            return self.controller.status(job_id)
        submit.selections, submit.calls = [], calls
        return submit


class OwnerSelectionTests(Fixture):
    def test_no_choice_is_the_selection_the_page_sends_as_it_opens(self):
        self.assertEqual(_owner_selection(self.controller, {}), self.page)
        everything = ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed", scope_preset="all", retain_percent=30)
        chosen = _owner_selection(everything, {})
        self.assertEqual((chosen["excluded"], chosen["retain_percent"]), ([], 30.0))
        self.assertEqual(set(chosen), set(self.page))  # the fields of a selection's schema, and no other

    def test_a_preset_with_locks_and_exclusions_means_what_it_means_to_the_planner(self):
        cases = ({"scope_preset": "core"}, {"scope_preset": "all"}, {"scope_preset": "all", "excluded": ["extra"]},
                 {"scope_preset": "core", "locked": ["extra"]}, {"scope_preset": "core", "locked": [], "excluded": []},
                 {"scope_preset": "all", "retain_percent": 12.5})
        for choice in cases:
            with self.subTest(choice=choice):
                chosen = _owner_selection(self.controller, choice)
                planned = plan_capabilities(self.root, self.manifest, **{key: value for key, value in choice.items()
                                                                         if key != "retain_percent"})
                self.assertEqual((chosen["locked"], chosen["excluded"]), (planned["locked"], planned["excluded"]))
                self.assertEqual(chosen["retain_percent"], float(choice.get("retain_percent", 50)))
                self.assertIs(type(chosen["retain_percent"]), float)
                self.assertEqual({key: chosen[key] for key in ("schema_version", "manifest_sha256")},
                                 {key: self.page[key] for key in ("schema_version", "manifest_sha256")})
        # One selection, however it was named, has one form (and so one request key).
        self.assertEqual(_owner_selection(self.controller, {"scope_preset": "core"}),
                         _owner_selection(self.controller, {"excluded": ["extra"], "retain_percent": 50}))
        # Only the size target was given: the scope stays the review's.
        chosen = _owner_selection(self.controller, {"retain_percent": 25})
        self.assertEqual((chosen["locked"], chosen["excluded"], chosen["retain_percent"]), ([], ["extra"], 25.0))

    def test_a_preset_alone_keeps_the_pins_the_review_was_started_with(self):
        # A review started with ``locked`` (what a scope check's closing or a trial's reduced tree made the host
        # keep) and the one call an unattended host is told to make, the preset and nothing else: before, that
        # selection was the preset without the pins, and its job started without what the review had shown.
        pinned = ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                     allow_execution=True, strategy="fixed", locked=["extra"])
        own = _owner_selection(pinned, {})
        self.assertEqual((own["locked"], own["excluded"]), (["extra"], []))
        self.assertEqual(_owner_selection(pinned, {"scope_preset": "core"}), own)  # the selection the receipt showed
        for choice, kept in (({"scope_preset": "all"}, (["extra"], [])),
                             ({"scope_preset": "core", "retain_percent": 25}, (["extra"], [])),
                             ({"scope_preset": "core", "excluded": []}, (["extra"], [])),  # no exclusion is none
                             # Its own pins, an empty list too, or an exclusion: the choice decides for itself.
                             ({"scope_preset": "core", "locked": []}, ([], ["extra"])),
                             ({"scope_preset": "core", "excluded": ["extra"]}, ([], ["extra"])),
                             ({"scope_preset": "core", "locked": ["extra"]}, (["extra"], []))):
            with self.subTest(choice=choice):
                chosen = _owner_selection(pinned, choice)
                self.assertEqual((chosen["locked"], chosen["excluded"]), kept)
        # A review started without pins is as it was: the preset is the preset.
        self.assertEqual(_owner_selection(self.controller, {"scope_preset": "core"})["locked"], [])

    def test_without_a_preset_locks_and_exclusions_stand_on_the_reviews_own_selection(self):
        # Review: an exclusion without a preset replaced the review's selection, so
        # `review-submit ID --exclude X` submitted every capability but X, wider than the core that was
        # reviewed, and a caller that sent [] for the lists it did not use got all features (or the
        # core) instead of the review's own selection. No page shows a selection before its job starts.
        graph = {"capabilities": [{"id": "core", "required": True}, {"id": "base"},
                                  {"id": "feature", "depends_on": ["base"]}, {"id": "extra"},
                                  {"id": "child", "parent": "extra"}]}
        outside = ["base", "child", "extra", "feature"]  # what a review of the core leaves out

        def chosen(excluded, choice):
            review = SimpleNamespace(_config={}, _plan={
                "manifest": graph, "manifest_sha256": "a" * 64, "retain_percent": 50, "locked": [], "excluded": excluded})
            selection = _owner_selection(review, choice)
            return selection["locked"], selection["excluded"]
        cases = (  # the review's exclusions, the owner's choice, the pins and exclusions submitted
            (outside, {}, [], outside),
            (outside, {"locked": [], "excluded": []}, [], outside),     # an empty list is a list not given
            (outside, {"excluded": []}, [], outside),
            (outside, {"excluded": ["extra"]}, [], outside),            # never wider than what was reviewed
            (outside, {"locked": ["feature"]}, ["feature"], ["child", "extra"]),  # a pin, with what it depends on
            (outside, {"locked": ["child"]}, ["child"], ["base", "feature"]),     # and with its parent
            (outside, {"locked": ["feature"], "excluded": ["child"]}, ["feature"], ["child", "extra"]),
            ([], {}, [], []),
            ([], {"locked": [], "excluded": []}, [], []),
            ([], {"excluded": ["extra"]}, [], ["extra"]),
            ([], {"locked": ["feature"]}, ["feature"], []),             # a pin takes nothing out of a review of all
            ([], {"locked": ["feature"], "excluded": ["extra"]}, ["feature"], ["extra"]),
            # A preset starts from the preset instead, as it did.
            ([], {"scope_preset": "core"}, [], outside),
            (outside, {"scope_preset": "all", "excluded": ["extra"]}, [], ["extra"]),
            (outside, {"scope_preset": "all", "locked": [], "excluded": []}, [], []),
        )
        for excluded, choice, pins, left_out in cases:
            with self.subTest(review=excluded, choice=choice):
                self.assertEqual(chosen(excluded, choice), (pins, left_out))
        with self.assertRaisesRegex(ValueError, "Unknown locked capability"):
            chosen(outside, {"locked": ["missing"]})

    def test_a_choice_that_is_no_choice_is_refused_before_anything_is_submitted(self):
        for choice in ([], "core", {"runner_argv": ["sh"]}, {"scope_preset": "everything"}, {"scope_preset": 1},
                       {"locked": "extra"}, {"locked": ["extra", "extra"]}, {"locked": ["missing"]},
                       {"excluded": [1]}, {"excluded": "extra"}, {"retain_percent": 0}, {"retain_percent": 101},
                       {"retain_percent": "50"}, {"retain_percent": True}, {"retain_percent": float("nan")}):
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                _owner_selection(self.controller, choice)


class OwnerSubmitRouteTests(Fixture):
    def test_only_the_owners_control_channel_submits(self):
        server = self.review()
        submit = self.accepting()
        with patch.object(self.controller, "submit", side_effect=submit):
            for refused in ({"token": self.secret}, {"token": "x" * 64}, {"Host": "evil.example"},
                            {"X-Forwarded-For": "203.0.113.1"}):
                with self.subTest(refused=refused):
                    self.assertEqual(self.control(server, {}, **refused)[0], 401)
            # The API's own credential reaches the API, never the control channel.
            self.assertEqual(self.post(server, "/_control/submit", {}, Authorization="Bearer " + self.secret)[0], 401)
            self.assertEqual(self.post(server, "/_control/submit", {})[0], 401)
        self.assertEqual(submit.calls, [])

    def test_request_boundaries_never_start_a_job(self):
        server = self.review()
        with patch.object(self.controller, "submit", side_effect=AssertionError("nothing may be submitted")):
            for body in ("[]", '{"scope_preset":"core","scope_preset":"all"}', '{"retain_percent":NaN}',
                         {"selection": {}}, {"scope_preset": "everything"}, "not json"):
                with self.subTest(body=body):
                    code, answer = self.control(server, body)
                    self.assertEqual((code, answer["error"]), (400, "Invalid submission"))
                    self.assertTrue(answer["detail"])
            self.assertEqual(self.control(server, json.dumps({"locked": ["x" * (64 * 1024)]}))[0], 413)
            self.assertEqual(self.control(server, {}, **{"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.jobs(), [])

    def test_the_selection_goes_the_way_the_pages_submit_goes(self):
        server = self.review()
        submit = self.accepting()
        with patch.object(self.controller, "submit", side_effect=submit):
            code, first = self.control(server, {})
            self.assertEqual(code, 202, first)
            # The same selection, named another way: the job it started comes back.
            self.assertEqual(self.control(server, {"scope_preset": "core"}), (202, first))
            code, other = self.control(server, {"retain_percent": 80})
            self.assertEqual(code, 202, other)
        self.assertEqual(submit.selections, [self.page, {**self.page, "retain_percent": 80.0}])
        keys = [key for key, _ in submit.calls]
        self.assertNotEqual(keys[0], keys[1])
        # The request key is made of what only the owner's side holds, with the selection.
        self.assertEqual(keys[0], "owner-" + digest({"token": server.control_token, "selection": self.page}))
        self.assertEqual(first["job_id"], submit.calls[0][1])
        # Another review of the same state root never answers with this review's job.
        twin = self.review()
        with patch.object(self.controller, "submit", side_effect=submit):
            code, apart = self.control(twin, {})
        self.assertEqual((code, apart["job_id"] == first["job_id"]), (202, False))
        self.assertNotIn(submit.calls[-1][0], keys)

    def test_one_selection_is_one_job_whether_the_page_or_the_owner_submits_it_first(self):
        # Review: on a local review the page's Submit and the owner's submission did not know each
        # other's job (the controller knows a request by its key, and the page's is random), so the
        # same selection started two jobs, in either order.
        server = self.review()
        submit = self.accepting()
        with patch.object(self.controller, "submit", side_effect=submit):
            code, first = self.submit_page(server, "page-request-1")
            self.assertEqual(code, 202, first)
            self.assertEqual(self.control(server, {}), (202, first))  # the page first
            code, second = self.control(server, {"retain_percent": 80})
            self.assertEqual((code, second["job_id"] == first["job_id"]), (202, False))
            # The owner first. The page sends the selection in its own form: an integer.
            self.assertEqual(self.submit_page(server, "page-request-2", retain_percent=80), (202, second))
            self.assertEqual(len(submit.calls), 2)
            # What is no selection of any job still reaches the controller, which refuses it.
            with patch.object(self.controller, "submit", side_effect=ValueError("no selection")) as refused:
                self.assertEqual(self.submit_page(server, "page-request-3", retain_percent="80")[0], 400)
                self.assertEqual(self.submit_page(server, "page-request-4", retain_percent=80, locked=[1])[0], 400)
            self.assertEqual(refused.call_count, 2)
            # Among its own submissions the page starts a job for each request, as it always did;
            # the owner is then answered with the newest job of the selection.
            code, third = self.submit_page(server, "page-request-5")
            self.assertEqual((code, third["job_id"] in (first["job_id"], second["job_id"])), (202, False))
            self.assertEqual(self.control(server, {}), (202, third))
        self.assertEqual(len({job for _, job in submit.calls}), 3)

    def test_only_jobs_this_review_started_answer_for_a_selection(self):
        # The same selection in the shared state root: another owner's job, a job that was there just
        # before this service started, and one whose record cannot be read.
        self.saved("d" * 32, self.page, profile="earlier-review-owner")
        self.saved("e" * 32, self.page)
        self.saved("f" * 32, self.page)
        (self.state / "jobs" / "jobs" / ("f" * 32) / "config.json").write_text("{not json")
        time.sleep(.05)
        server = self.review()
        submit = self.accepting()
        with patch.object(self.controller, "submit", side_effect=submit):
            code, job = self.control(server, {})
            self.assertEqual(self.control(server, {}), (202, job))
        self.assertEqual((code, len(submit.calls)), (202, 1))
        self.assertNotIn(job["job_id"], ("d" * 32, "e" * 32, "f" * 32))

    def test_submissions_at_once_start_one_job_for_one_selection(self):
        server = self.review()
        submit = self.accepting()
        with patch.object(self.controller, "submit", side_effect=submit), ThreadPoolExecutor(4) as pool:
            answers = list(pool.map(lambda index: self.submit_page(server, "page-request") if index == 2
                                    else self.control(server, {}), range(4)))
        self.assertEqual({code for code, _ in answers}, {202})
        self.assertEqual(len({answer["job_id"] for _, answer in answers}), 1)
        self.assertEqual(len({job for _, job in submit.calls}), 1)

    def test_the_owner_gets_the_job_the_pages_submit_started(self):
        server = self.review()
        code, job = self.submit_page(server, "page-request-1")
        self.assertEqual(code, 202, job)
        code, same = self.control(server, {})
        self.assertEqual((code, same["job_id"]), (202, job["job_id"]))
        self.assertEqual(self.jobs(), [job["job_id"]])
        self.assertEqual(self.finish(job["job_id"])["status"], "completed_with_gaps")

    def test_a_refusal_tells_the_owner_why_and_a_browser_only_what_it_may_read(self):
        from nanolize.execution import IdempotencyConflict, RunnerArgvRefused
        from nanolize.execution_readiness import ReadinessBlocked
        server = self.review()
        blocked = ReadinessBlocked([{"code": "selected_leaf_checks_missing", "capabilities": ["extra"]}])
        cases = ((ValueError("no runner for /private/tests"), 400, "no runner for /private/tests"),
                 (RunnerArgvRefused("not found: /private/codex"), 409, "not found: /private/codex"),
                 (IdempotencyConflict("The running tool contract changed; restart this review"), 409, "restart this review"),
                 (KeyError("/private/key"), 400, "KeyError"),
                 (blocked, 422, None), (TypeError("private bug"), 503, "TypeError: private bug"))
        for error, status, detail in cases:
            with self.subTest(error=type(error).__name__), patch.object(self.controller, "submit", side_effect=error), \
                    patch("sys.stderr", io.StringIO()):
                code, answer = self.control(server, {})
                self.assertEqual(code, status, answer)
                if detail is None:  # the readiness refusal's public words are the whole reason
                    self.assertEqual(set(answer), {"error"})
                    self.assertIn("selected_leaf_checks_missing (extra)", answer["error"])
                else:
                    self.assertIn(detail, answer["detail"])
                browser_code, browser = self.post(server, "/api/jobs", self.selection, Authorization="Bearer " + self.secret,
                                                  **{"Idempotency-Key": "browser-key"})
                self.assertEqual((browser_code, set(browser)), (status, {"error"}))
                self.assertEqual(browser["error"], answer["error"])  # the same refusal, without its private words
                self.assertNotIn("private", json.dumps(browser))
        self.assertEqual(self.jobs(), [])

    def test_a_certain_failure_tells_the_owner_which_check_and_files_and_a_browser_the_code(self):
        from nanolize.execution_readiness import ReadinessBlocked
        server = self.review()
        blocked = ReadinessBlocked([{"code": "check_freezes_production_source", "check": "script-syntax",
                                    "paths": ["tools/run.sh"],
                                    "detail": "Check script-syntax would freeze production source (tools/run.sh)."}])
        with patch.object(self.controller, "submit", side_effect=blocked), patch("sys.stderr", io.StringIO()):
            code, answer = self.control(server, {})
            browser_code, browser = self.post(server, "/api/jobs", self.selection, Authorization="Bearer " + self.secret,
                                              **{"Idempotency-Key": "browser-key"})
        self.assertEqual((code, browser_code), (422, 422))
        self.assertEqual(set(browser), {"error"})
        self.assertNotIn("tools/run.sh", json.dumps(browser))
        self.assertEqual(answer["error"], browser["error"])
        # The owner's channel says what to correct: the detail holds the public words and the audit's own.
        self.assertTrue(answer["detail"].startswith(answer["error"]))
        self.assertIn("Check script-syntax would freeze production source (tools/run.sh).", answer["detail"])
        self.assertEqual(self.jobs(), [])

    def test_a_review_started_without_execution_allowed_refuses(self):
        unauthorized = ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                           strategy="fixed")
        code, answer = self.control(self.review(unauthorized), {})
        self.assertEqual((code, answer["error"]), (403, "Execution was not enabled by the owner"))
        self.assertEqual(self.jobs(), [])

    def test_a_job_runs_from_the_owners_submission_as_from_the_pages(self):
        server = self.review()
        code, job = self.control(server, {})
        self.assertEqual(code, 202, job)
        self.assertEqual(job["status_url"], "/api/jobs/" + job["job_id"])
        self.assertNotIn("task_effort_enabled", job)
        saved = json.loads((self.state / "jobs" / "jobs" / job["job_id"] / "config.json").read_text())
        self.assertEqual(saved["selection"], self.page)
        code, again = self.control(server, {"excluded": ["extra"]})
        self.assertEqual((code, again["job_id"]), (202, job["job_id"]))
        code, paged = self.submit_page(server, "page-request-1")  # the page's Submit of the same selection
        self.assertEqual((code, paged["job_id"]), (202, job["job_id"]))
        # The checks of the page's Submit hold here too: a scope whose leaf has no check does not start.
        code, refused = self.control(server, {"scope_preset": "all"})
        self.assertEqual(code, 422, refused)
        self.assertIn("selected_leaf_checks_missing (extra)", refused["error"])
        self.assertEqual(self.jobs(), [job["job_id"]])
        self.assertEqual(self.finish(job["job_id"])["status"], "completed_with_gaps")
        self.assertEqual((self.root / "core.py").read_text(), "def answer():\n    x=42\n    return x\n")


class SubmitCodeTests(Fixture):
    """Safety recheck (F17): what a submission without the page must name beside the control token."""

    def test_a_code_is_twelve_unambiguous_characters_and_only_its_digest_is_kept(self):
        code, kept = new_submit_code()
        self.assertRegex(code, r"\A[%s]{4}-[%s]{4}-[%s]{4}\Z" % ((CODE_ALPHABET,) * 3))
        self.assertFalse(set("IO01") & set(CODE_ALPHABET))
        self.assertEqual(set(kept), {"salt", "sha256"})
        self.assertNotIn(code, json.dumps(kept))
        self.assertEqual(kept["sha256"], _code_digest(kept["salt"], code))
        self.assertNotEqual(new_submit_code()[0], code)
        # As a person types it: neither case nor hyphens and spaces count.
        self.assertEqual(_code_digest("s", "abcd efgh-jklm "), _code_digest("s", "ABCDEFGHJKLM"))
        self.assertNotEqual(_code_digest("s", "ABCDEFGHJKLM"), _code_digest("t", "ABCDEFGHJKLM"))

    def test_the_control_token_alone_starts_nothing(self):
        server = self.review()
        with patch.object(self.controller, "submit", side_effect=AssertionError("nothing may be submitted")):
            for code in (None, "", "   ", 7, ["ABCD-EFGH-JKLM"]):
                with self.subTest(code=code):
                    status, answer = self.control(server, {"submit_code": code} if code is not None else {}, code=None)
                    self.assertEqual(status, 403, answer)
                    self.assertIn("A submit code is required", answer["error"])
            status, answer = self.control(server, {}, code="ABCD-EFGH-JKLN")
            self.assertEqual(status, 403, answer)
            self.assertIn("not this review's (wrong code 1 of %d" % CODE_ATTEMPTS, answer["error"])
            # A choice that would be refused for itself is not looked at without the code.
            status, answer = self.control(server, {"scope_preset": "everything"}, code="ABCD-EFGH-JKLN")
            self.assertEqual((status, set(answer)), (403, {"error"}))
        self.assertEqual(self.jobs(), [])
        # A service that was given no code takes no submission without its page at all.
        bare = self.review(submit=None)
        with patch.object(self.controller, "submit", side_effect=AssertionError("nothing may be submitted")):
            status, answer = self.control(bare, {})
        self.assertEqual((status, answer["error"]), (403, "This review has no submit code; submit on its page"))

    def test_the_code_as_it_is_typed_submits_and_a_repeat_returns_the_job(self):
        server = self.review()
        submit = self.accepting()
        with patch.object(self.controller, "submit", side_effect=submit):
            status, job = self.control(server, {}, code="abcd efgh jklm")
            self.assertEqual(status, 202, job)
            self.assertEqual(self.control(server, {}), (202, job))
        self.assertEqual(len(submit.calls), 1)

    def test_after_the_last_wrong_code_no_submission_without_the_page_is_taken(self):
        server = self.review()
        submit = self.accepting()
        with patch.object(self.controller, "submit", side_effect=submit):
            # A missing code is no guess, and a right one does not give the wrong ones back.
            self.assertEqual(self.control(server, {}, code=None)[0], 403)
            self.assertEqual(self.control(server, {}, code="ZZZZ-ZZZZ-ZZZ2")[0], 403)
            status, job = self.control(server, {})
            self.assertEqual(status, 202, job)
            for wrong in range(2, CODE_ATTEMPTS + 1):
                status, answer = self.control(server, {}, code="ZZZZ-ZZZZ-ZZZ%d" % wrong)
                self.assertEqual(status, 403, answer)
                self.assertIn("wrong code %d of %d" % (wrong, CODE_ATTEMPTS), answer["error"])
            for code in (CODE, "ZZZZ-ZZZZ-ZZZ9", None):
                status, answer = self.control(server, {}, code=code)
                self.assertEqual(status, 403, answer)
                self.assertIn("takes no submission without its page any more: %d wrong submit codes" % CODE_ATTEMPTS,
                              answer["error"])
            # The page's Submit is a person's, and is not affected.
            self.assertEqual(self.submit_page(server, "page-request-1"), (202, job))
            self.assertEqual(self.submit_page(server, "page-request-2", retain_percent=80)[0], 202)
        self.assertEqual(len(submit.calls), 2)

    def test_wrong_codes_at_once_are_each_counted(self):
        server = self.review()
        with patch.object(self.controller, "submit", side_effect=AssertionError("nothing may be submitted")), \
                ThreadPoolExecutor(8) as pool:
            answers = list(pool.map(lambda index: self.control(server, {}, code="ZZZZ-ZZZZ-ZZ%02d" % index), range(16)))
        self.assertEqual({status for status, _ in answers}, {403})
        self.assertEqual(server.wrong_codes, CODE_ATTEMPTS)
        self.assertEqual(sum("wrong code" in answer["error"] for _, answer in answers), CODE_ATTEMPTS)


class PublicReviewOwnerSubmitTests(Fixture):
    """A public review: the owner's submission passes the gateway, so the review's quota counts it."""

    def setUp(self):
        super().setUp()
        self.private = self.review(public=True)
        self.gateway = self.serve(public_review.PublicReviewServer(
            self.private.url, self.secret, b"<html>Review</html>", origin="https://review.example.test",
            manifest_sha256=self.controller.plan["manifest_sha256"],
            operation_contract_digest=self.controller.operation_contract_digest,
            state_path=self.base / "public-jobs.json"))
        self.submit = self.accepting()
        patcher = patch.object(self.controller, "submit", side_effect=self.submit)
        patcher.start()
        self.addCleanup(patcher.stop)

    def browser(self, selection=None, path="/api/jobs", key="browser-key"):
        """A browser's request to the public page, in a session of its own."""
        connection = http.client.HTTPConnection("127.0.0.1", self.gateway.server_port, timeout=30)
        try:
            connection.request("GET", "/", headers={"Host": "review.example.test"})
            response = connection.getresponse()
            response.read()
            cookie = response.headers["Set-Cookie"].split(";", 1)[0]
        finally:
            connection.close()
        body = {**self.page, "operation_contract_digest": self.controller.operation_contract_digest, **(selection or {})}
        if path != "/api/jobs":
            body = {"operation_contract_digest": self.controller.operation_contract_digest}
        return self.post(self.gateway, path, body, Host="review.example.test", Origin="https://review.example.test",
                         Cookie=cookie, **{"Idempotency-Key": key})

    def test_the_quota_holds_until_the_gateway_is_there(self):
        code, answer = self.control(self.private, {})
        self.assertEqual(code, 503, answer)
        self.assertIn("still starting", answer["error"])
        self.assertEqual(self.submit.calls, [])

    def test_the_owners_job_fills_the_quota_and_is_the_job_of_its_selection(self):
        self.private.gateway = self.gateway
        code, job = self.control(self.private, {})
        self.assertEqual(code, 202, job)
        self.assertEqual(self.submit.selections, [self.page])
        self.assertTrue(self.submit.calls[0][0].startswith("public-"))  # the key a browser's submission gets
        [record] = self.gateway.state["submissions"].values()
        self.assertEqual((record["owner"], record["job_id"]), ("owner", job["job_id"]))
        # Again, by the owner or by a browser that sends the page as it opens: that job, no other.
        self.assertEqual(self.control(self.private, {"scope_preset": "core"})[1]["job_id"], job["job_id"])
        code, replay = self.browser()
        self.assertEqual((code, replay["job_id"]), (202, job["job_id"]))
        # The review's one job is taken: another selection is refused to the owner and to a browser alike.
        code, refused = self.control(self.private, {"retain_percent": 80})
        self.assertEqual(code, 429, refused)
        self.assertIn("job limit", refused["error"])
        self.assertEqual(self.browser({"retain_percent": 80}, key="other")[0], 429)
        self.assertEqual(len(self.submit.calls), 1)
        # No browser controls the owner's job.
        self.assertEqual(self.browser(path="/api/jobs/" + job["job_id"] + "/cancel")[0], 403)

    def test_a_job_a_browser_started_is_returned_to_the_owner(self):
        self.private.gateway = self.gateway
        code, job = self.browser()
        self.assertEqual(code, 202, job)
        code, same = self.control(self.private, {})
        self.assertEqual((code, same["job_id"]), (202, job["job_id"]))
        self.assertEqual(self.control(self.private, {"retain_percent": 80})[0], 429)
        self.assertEqual(len(self.submit.calls), 1)

    def test_a_job_the_owners_local_page_started_is_returned_through_the_gateway(self):
        # The owner's page on loopback submits beside the gateway, which does not know that job.
        self.private.gateway = self.gateway
        code, job = self.submit_page(self.private, "local-page-request")
        self.assertEqual(code, 202, job)
        code, same = self.control(self.private, {})
        self.assertEqual((code, same["job_id"]), (202, job["job_id"]))
        self.assertEqual(len(self.submit.calls), 1)
        [record] = self.gateway.state["submissions"].values()
        self.assertEqual((record["owner"], record["job_id"]), ("owner", job["job_id"]))

    def test_no_visitor_can_take_the_owners_request_key(self):
        # Review: the key was "owner-<review id>-<digest of the selection>", and the public page shows
        # both. Under a quota of 3 a visitor sent another selection under that key, and the owner's
        # own selection was then refused: "This request key already belongs to another selection".
        self.gateway = self.private.gateway = self.serve(public_review.PublicReviewServer(
            self.private.url, self.secret, b"<html>Review</html>", origin="https://review.example.test",
            manifest_sha256=self.controller.plan["manifest_sha256"],
            operation_contract_digest=self.controller.operation_contract_digest,
            state_path=self.base / "public-jobs-of-three.json", max_jobs=3))
        shown = getattr(self.private, "review_id", "c" * 32)  # a review's id is on its page
        for guess in ("owner-" + shown + "-" + digest(self.page), "owner-" + digest(self.page)):
            code, taken = self.browser({"retain_percent": 80}, key=guess)
            self.assertEqual(code, 202, taken)
        code, job = self.control(self.private, {})
        self.assertEqual(code, 202, job)
        self.assertEqual((job["job_id"] == taken["job_id"], self.submit.selections[-1]), (False, self.page))

    def test_a_refused_submission_leaves_the_quota_free(self):
        self.private.gateway = self.gateway
        with patch.object(self.controller, "submit", side_effect=ValueError("no runner for /private/tests")):
            code, answer = self.control(self.private, {})
        self.assertEqual((code, answer["detail"]), (400, "no runner for /private/tests"))
        self.assertEqual(self.gateway.state["submissions"], {})
        self.assertEqual(self.control(self.private, {})[0], 202)
        self.assertNotIn("private", self.base.joinpath("public-jobs.json").read_text())

    def test_the_service_gives_its_gateway_to_the_owners_submissions(self):
        # The service of a public review, with everything it starts replaced: what it builds is read.
        spawn = Mock()
        spawn.Popen.return_value.configure_mock(pid=1, **{"poll.return_value": 1})  # it "exits" at once
        with patch.object(execution_server, "subprocess", spawn), self.assertRaisesRegex(OSError, "failed to start"):
            start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                   allow_execution=True, strategy="fixed",
                                   public=True, public_origin="https://review.example.test")
        payload = spawn.Popen.return_value.stdin.write.call_args.args[0]
        server = Mock(url="http://127.0.0.1:12345", gateway=None)
        with patch("sys.stdin", SimpleNamespace(buffer=io.BytesIO(payload))), \
                patch.object(execution_server, "ExecutionController"), \
                patch.object(execution_server, "_review_plan"), \
                patch.object(execution_server, "write_capability_view",
                             side_effect=lambda plan, output, **options: output.write_bytes(b"<html>Review</html>")), \
                patch.object(execution_server, "_save_plan"), \
                patch.object(execution_server, "ReviewServer", return_value=server) as made, \
                patch.object(public_review, "PublicReview") as public:
            public.return_value.start.return_value = {"url": "https://review.example.test/", "public": True}
            execution_server._worker()
        self.assertIs(made.call_args.kwargs["public"], True)
        self.assertIs(server.gateway, public.return_value.gateway)


class Responder:
    """A control channel that answers every request with one prepared answer and starts nothing."""

    def __init__(self, test, status, body, delay=0):
        seen = self.seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append((self.path, self.headers["Authorization"], json.loads(raw) if raw else None))
                time.sleep(delay)
                answer = body if isinstance(body, bytes) else json.dumps(body).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(answer)))
                    self.end_headers()
                    self.wfile.write(answer)
                except OSError:
                    pass  # the caller stopped waiting

            do_GET = do_POST

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .05}, daemon=True).start()
        test.addCleanup(self.server.server_close)
        test.addCleanup(self.server.shutdown)
        self.port = self.server.server_address[1]


class SubmitClientTests(unittest.TestCase):
    """submit_execution_review against the records a review leaves and a stand-in control channel."""

    record = records.ReviewStopTests.record

    def setUp(self):
        records.ReviewStopTests.setUp(self)
        (self.directory / "control.json").write_text(json.dumps({"token": "control", "submit": KEPT}))

    def submit(self, **choice):
        return submit_execution_review(self.state, records.REVIEW, allow_execution=True, submit_code=CODE, **choice)

    def test_execution_must_be_allowed_before_anything_is_read_or_sent(self):
        channel = Responder(self, 202, {"job_id": "a" * 32, "status": "queued"})
        self.record("ready", channel.port)
        for call in (lambda: submit_execution_review(self.state, records.REVIEW),
                     lambda: submit_execution_review(self.state / "missing", "not-a-review")):
            with self.assertRaisesRegex(PermissionError, "allow_execution=True"):
                call()
        self.assertEqual(channel.seen, [])
        with self.assertRaises(FileNotFoundError):  # a review that never became ready has no receipt
            submit_execution_review(self.state, "d" * 32, allow_execution=True, submit_code=CODE)

    def test_without_the_submit_code_nothing_is_read_or_sent(self):
        channel = Responder(self, 202, {"job_id": "a" * 32, "status": "queued"})
        self.record("ready", channel.port)
        for code in (None, "", "  ", 7):
            with self.subTest(code=code), self.assertRaisesRegex(PermissionError, "requires its submit code") as raised:
                submit_execution_review(self.state, records.REVIEW, allow_execution=True, submit_code=code)
            self.assertIn("Nothing was submitted", str(raised.exception))
        with self.assertRaisesRegex(PermissionError, "requires its submit code"):  # before the review is looked for
            submit_execution_review(self.state / "missing", "d" * 32, allow_execution=True)
        self.assertEqual(channel.seen, [])

    def test_a_review_an_older_nanolize_started_has_no_code_to_name(self):
        channel = Responder(self, 202, {"job_id": "a" * 32, "status": "queued"})
        self.record("ready", channel.port)
        (self.directory / "control.json").write_text(json.dumps({"token": "control"}))
        with self.assertRaisesRegex(OSError, "no submit code: it was started by an older nanolize. Nothing was submitted"):
            self.submit()
        self.assertEqual(channel.seen, [])

    def test_the_choice_goes_to_the_control_channel_and_the_jobs_record_comes_back(self):
        record = {"job_id": "a" * 32, "status": "queued", "phase": "queued", "status_url": "/api/jobs/" + "a" * 32}
        channel = Responder(self, 202, record)
        self.record("ready", channel.port)
        self.assertEqual(self.submit(), record)
        self.assertEqual(self.submit(scope_preset="all", locked=["a"], excluded=[], retain_percent=25), record)
        self.assertEqual(channel.seen, [
            ("/_control/submit", "Bearer control", {"submit_code": CODE}),
            ("/_control/submit", "Bearer control", {"scope_preset": "all", "locked": ["a"], "excluded": [],
                                                    "retain_percent": 25, "submit_code": CODE})])
        with self.assertRaises(ValueError):  # no JSON number
            self.submit(retain_percent=float("nan"))
        self.assertEqual(len(channel.seen), 2)

    def test_a_refusal_is_raised_with_its_reason(self):
        cases = ((400, {"error": "Invalid selection; reload", "detail": "no runner for the test design"}, ValueError,
                  "refused this submission: no runner for the test design"),
                 (422, {"error": "This selection cannot start: selected_leaf_checks_missing (extra)."}, ValueError,
                  "selected_leaf_checks_missing \\(extra\\)"),
                 (429, {"error": "This review has reached its job limit"}, ValueError, "job limit"),
                 (403, {"error": "Execution was not enabled by the owner"}, PermissionError, "not enabled by the owner"),
                 (403, {"error": "The submit code is not this review's (wrong code 1 of 5)"}, PermissionError,
                  "refused this submission: The submit code is not this review's"),
                 (401, {"error": "Local owner control authorization required"}, OSError, "has\\s+stopped"),
                 (404, {"error": "Route not found"}, OSError, "older nanolize"),
                 (404, {"error": "Job not found"}, ValueError, "refused this submission: Job not found"),
                 (503, {"error": "The execution service could not accept this job", "detail": "TypeError: bug"}, OSError,
                  "TypeError: bug.*service.log"),
                 (500, b"<html>no json</html>", OSError, "HTTP 500"),
                 (202, {"status": "queued"}, OSError, "without a job"),
                 (202, b"not json", OSError, "without a job"))
        for status, body, error, text in cases:
            with self.subTest(status=status, body=body):
                self.record("ready", Responder(self, status, body).port)
                with self.assertRaisesRegex(error, text) as raised:
                    self.submit()
                self.assertIs(type(raised.exception), error)

    def test_the_control_channel_is_opened_directly_whatever_proxy_the_environment_names(self):
        # Review: urlopen follows http_proxy, so the control token went to the proxy and the proxy's
        # answer was taken for the review's. review-status and review-stop did that before; the
        # token now also starts paid jobs.
        record = {"job_id": "a" * 32, "status": "ready"}
        channel, proxy = Responder(self, 202, record), Responder(self, 202, {"job_id": "f" * 32, "status": "stopped"})
        self.record("ready", channel.port)
        named = {name: "http://127.0.0.1:%d" % proxy.port for name in ("http_proxy", "HTTP_PROXY")}
        with patch.dict(os.environ, {**named, "no_proxy": "", "NO_PROXY": ""}), \
                patch.object(urllib.request, "_opener", None):  # the default opener reads the environment anew
            self.assertEqual(self.submit(), record)
            self.assertEqual(execution_review_status(self.state, records.REVIEW)["status"], "ready")
            self.assertEqual(stop_execution_review(self.state, records.REVIEW)["status"], "ready")
        self.assertEqual(proxy.seen, [])
        self.assertEqual([(path, token) for path, token, _ in channel.seen],
                         [(path, "Bearer control") for path in ("/_control/submit", "/_control/status", "/_control/stop")])

    def test_a_service_that_is_gone_or_silent_is_told_apart(self):
        self.record("stopped")
        with self.assertRaisesRegex(OSError, "does not answer \\(its last recorded status is stopped\\): nothing was submitted"):
            self.submit()
        self.record("ready", Responder(self, 202, {"job_id": "a" * 32}, delay=2).port)
        with patch.object(execution_server, "SUBMIT_SECONDS", .2), \
                self.assertRaisesRegex(OSError, "may have been accepted. Submit the same selection again"):
            self.submit()


class DetachedReviewSubmitTests(Fixture):
    def test_a_started_review_is_submitted_once_and_ends_with_its_job(self):
        receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed", unattended=True)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        code = receipt["submit_code"]

        def submit(**choice):
            return submit_execution_review(self.state, receipt["review_id"], allow_execution=True, submit_code=code,
                                           **choice)
        with self.assertRaisesRegex(ValueError, "refused this submission: This selection cannot start: "
                                                "selected_leaf_checks_missing \\(extra\\)"):
            submit(scope_preset="all")
        with self.assertRaisesRegex(ValueError, "refused this submission: Unknown locked or excluded capability"):
            submit(excluded=["missing"])
        with self.assertRaisesRegex(PermissionError, "refused this submission: The submit code is not this review's"):
            submit_execution_review(self.state, receipt["review_id"], allow_execution=True, submit_code="ZZZZ-ZZZZ-ZZZZ")
        self.assertEqual(self.jobs(), [])
        job = submit()
        self.assertEqual(job["status_url"], "/api/jobs/" + job["job_id"])
        again = submit(scope_preset="core", retain_percent=50)
        self.assertEqual(again["job_id"], job["job_id"])
        self.assertEqual(self.jobs(), [job["job_id"]])
        saved = json.loads((self.state / "jobs" / "jobs" / job["job_id"] / "config.json").read_text())
        self.assertEqual(saved["selection"], self.page)
        # The service ends by itself once its job needs nothing more, as after the page's Submit.
        directory = self.state / "reviews" / receipt["review_id"]
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and json.loads((directory / "receipt.json").read_text())["status"] != "stopped":
            time.sleep(.2)
        self.assertEqual(execution_job_status(self.state, receipt["review_id"], job["job_id"])["status"],
                         "completed_with_gaps")
        with self.assertRaisesRegex(OSError, "last recorded status is stopped"):
            submit()
        self.assertEqual(self.jobs(), [job["job_id"]])

    def test_only_a_review_started_for_an_unattended_run_gives_its_code_in_the_receipt(self):
        seen = []
        attended = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                          allow_execution=True, strategy="fixed",
                                          on_submit_code=seen.append)
        self.addCleanup(stop_execution_review, self.state, attended["review_id"])
        unattended = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                            allow_execution=True, strategy="fixed",
                                            unattended=True)
        self.addCleanup(stop_execution_review, self.state, unattended["review_id"])
        # The person at the terminal is told the code (on_submit_code); the receipt holds none.
        self.assertNotIn("submit_code", attended)
        self.assertNotIn("unattended", attended)
        self.assertRegex(seen[0], r"\A[A-Z2-9]{4}-[A-Z2-9]{4}-[A-Z2-9]{4}\Z")
        self.assertEqual(len(seen), 1)
        self.assertRegex(unattended["submit_code"], r"\A[A-Z2-9]{4}-[A-Z2-9]{4}-[A-Z2-9]{4}\Z")
        self.assertIs(unattended["unattended"], True)
        # What the review says about itself afterwards: that it is unattended, never the code.
        for receipt, code, marked in ((attended, seen[0], False), (unattended, unattended["submit_code"], True)):
            status = execution_review_status(self.state, receipt["review_id"])
            self.assertEqual((status["status"], status.get("unattended", False)), ("ready", marked))
            self.assertNotIn("submit_code", status)
            directory = self.state / "reviews" / receipt["review_id"]
            kept = "".join(path.read_text(errors="replace") for path in directory.iterdir() if path.is_file())
            self.assertNotIn(code, kept)
            self.assertNotIn(code.replace("-", ""), kept)
            self.assertEqual(set(json.loads((directory / "control.json").read_text())["submit"]), {"salt", "sha256"})
        # A tool that was given no code cannot submit the attended review; who has it can.
        with self.assertRaisesRegex(PermissionError, "requires its submit code"):
            submit_execution_review(self.state, attended["review_id"], allow_execution=True)
        with self.assertRaisesRegex(PermissionError, "not this review's"):
            submit_execution_review(self.state, attended["review_id"], allow_execution=True,
                                    submit_code=unattended["submit_code"])
        self.assertEqual(self.jobs(), [])
        for refused in ("yes", 1, None):
            with self.subTest(unattended=refused), self.assertRaisesRegex(ValueError, "unattended must be a boolean"):
                start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                       allow_execution=True, strategy="fixed", unattended=refused)


class SubmitAdapterTests(unittest.TestCase):
    """The command and the MCP tool hand the same call to the one operation."""

    def invoke(self, *arguments):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(["review-submit", "a" * 32, "--state-root", "state", "--json", *arguments])
        return code, json.loads(output.getvalue())

    def test_the_command_forwards_the_choice_and_reports_a_job_that_did_not_start(self):
        record = {"job_id": "b" * 32, "status": "queued"}
        with patch("nanolize.execution_server.submit_execution_review", return_value=record) as operation:
            self.assertEqual(self.invoke("--allow-execution", "--submit-code", CODE), (0, record))
            operation.assert_called_once_with("state", "a" * 32, scope_preset=None, locked=None, excluded=None,
                                              retain_percent=None, allow_execution=True, submit_code=CODE)
            self.invoke("--scope", "all", "--lock", "a", "--lock", "b", "--exclude", "c", "--retain", "25")
            operation.assert_called_with("state", "a" * 32, scope_preset="all", locked=["a", "b"], excluded=["c"],
                                         retain_percent=25.0, allow_execution=False, submit_code=None)
        failed = {"job_id": "b" * 32, "status": "failed", "error": "Worker startup failed."}
        with patch("nanolize.execution_server.submit_execution_review", return_value=failed):
            self.assertEqual(self.invoke("--allow-execution"), (1, failed))

    def test_the_command_refuses_without_authorization_and_names_a_refusal(self):
        code, error = self.invoke()
        self.assertEqual((code, error["error"]), (2, "PermissionError"))
        code, error = self.invoke("--allow-execution")  # authorized, and no code: nothing is looked for or sent
        self.assertEqual((code, error["error"]), (2, "PermissionError"))
        self.assertIn("requires its submit code", error["message"])
        with patch("nanolize.execution_server.submit_execution_review",
                   side_effect=ValueError("The review refused this submission: job limit")):
            code, error = self.invoke("--allow-execution")
        self.assertEqual((code, error["error"], error["message"]),
                         (2, "ValueError", "The review refused this submission: job limit"))

    def test_the_tool_forwards_the_choice_and_raises_a_refusal_as_a_tool_error(self):
        record = {"job_id": "b" * 32, "status": "queued"}
        with patch("nanolize.execution_server.submit_execution_review", return_value=record) as operation:
            self.assertEqual(mcp_server.submit_execution_review("state", "a" * 32), record)
            operation.assert_called_once_with("state", "a" * 32, scope_preset=None, locked=None, excluded=None,
                                              retain_percent=None, allow_execution=False, submit_code=None)
            mcp_server.submit_execution_review("state", "a" * 32, scope_preset="all", locked=["a"], excluded=["c"],
                                               retain_percent=25, allow_execution=True, submit_code=CODE)
            operation.assert_called_with("state", "a" * 32, scope_preset="all", locked=["a"], excluded=["c"],
                                         retain_percent=25, allow_execution=True, submit_code=CODE)
        with self.assertRaisesRegex(mcp_server.ToolError, "PermissionError: .*allow_execution=True"):
            mcp_server.submit_execution_review("state", "a" * 32)
        with self.assertRaisesRegex(mcp_server.ToolError, "PermissionError: .*requires its submit code"):
            mcp_server.submit_execution_review("state", "a" * 32, allow_execution=True)


if __name__ == "__main__":
    unittest.main()
