# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where the references between capabilities are: told to a review's own page on its owner's machine,
and to nobody else.

The binding report beside the index (the report of understanding.bind_understanding, which
cli_workflow.bind_understanding_artifacts writes there) names files, lines and symbols of the
original, and the pairs the index only guessed at. structure_details reduces it
for a page; the review service answers its own page with it on a route that a public review's
gateway does not forward. The reports here are written by hand in the report's format: no index is
built and no manifest is bound.
"""
import http.client
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from nanolize import public_review, structure_details
from nanolize.execution_server import STRUCTURE_ROUTE, ReviewServer, start_execution_review, stop_execution_review
from nanolize.public_view import _public_plan
from nanolize.structure_details import local_details
from nanolize.viewer import write_capability_view
import test_execution_server as fixtures
import test_scope_check as checks
import test_scope_submit as scoped

GRAPH, OWNERSHIP, MANIFEST = "1" * 64, "2" * 64, "3" * 64
SYMBOL = "Visualizer::overlay_private_symbol"  # a symbol's name: on the owner's page, never on a public one
HINTED = "BaseTracker::update_hinted_symbol"   # the symbol of a hint pair's place


def block(capabilities=("core", "extra")):
    """The structure block of a bound manifest (schema_version 2), as the manifest holds it."""
    first, second = capabilities
    return {
        "schema_version": 2, "provider": "codegraph", "review_status": "owner_reviewed", "behavior_verified": False,
        "graph_sha256": GRAPH, "tool": {"version": "1.6.4", "extraction_version": "29"},
        "source": {"git_head": "a" * 40, "content_sha256": "b" * 64, "files": {}}, "ownership_sha256": OWNERSHIP,
        "nodes": [{"capability_id": name, "kind": "capability", "files": 1, "indexed_files": 1, "symbols": 2}
                  for name in capabilities],
        "relations": [{"source": second, "target": first, "kind": "related", "evidence": "extracted",
                       "counts": {"imports": 1, "calls": 2}, "from_init": 0, "modules": 0}],
        "coverage": {"source_files": 2, "mapped_source_files": 2, "unmapped_source_files": 0, "unindexed_source_files": 0},
        "diagnostics": [{"code": "planning_only", "message": "Planning information only."}],
    }


def report(**changes):
    """A binding report as the bind writes it, for a plan of the capabilities core and extra."""
    place = {"path": "extra.py", "line": 7, "kind": "calls", "to": "core.py", "name": SYMBOL}
    return {
        "schema_version": 1, "operation": "understanding_binding", "behavior_verified": False,
        "manifest_sha256": MANIFEST, "graph_sha256": GRAPH, "ownership_sha256": OWNERSHIP,
        "tool": {"version": "1.6.4", "extraction_version": "29"}, "indexed_at_commit": "c" * 40,
        "source_binding": {"git_head": "a" * 40, "content_sha256": "b" * 64},
        "counts": {"capabilities": 2, "fact_pairs": 1},
        "sites": {"extra -> core": [{"path": "extra.py", "line": 1, "kind": "imports", "to": "core.py", "name": "answer"},
                                    place, {**place, "line": 9}]},
        "hints": {"core -> extra": {"counts": {"calls": 1}, "sites": [
            {"path": "core.py", "line": 3, "kind": "calls", "to": "extra.py", "name": HINTED, "resolved_by": "instance-method"}]}},
        "not_indexed": ["extra.py"], "declared_without_edge": [], "undeclared_pairs": ["extra -> core"],
        **changes,
    }


def plan(**changes):
    return {"manifest_sha256": MANIFEST, "understanding": block(),
            "capabilities": [{"id": "core"}, {"id": "extra"}],
            "inventory": {"core.py": {"lines": 3}, "extra.py": {"lines": 32}}, **changes}


def write_report(store, value, name=None, tree="tree-1"):
    directory = Path(store) / tree
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (name or "binding-" + MANIFEST[:16] + ".json")
    target.write_text(json.dumps(value), encoding="utf-8")
    return target


EXPECTED = {
    "schema_version": 1, "available": True, "sites_per_pair": 50, "left_out": 0,
    "sites": {"extra -> core": {"total": 3, "sites": [
        {"path": "extra.py", "line": 1, "kind": "imports", "to": "core.py", "name": "answer"},
        {"path": "extra.py", "line": 7, "kind": "calls", "to": "core.py", "name": SYMBOL},
        {"path": "extra.py", "line": 9, "kind": "calls", "to": "core.py", "name": SYMBOL}]}},
    "hints": {"core -> extra": {"counts": {"calls": 1}, "total": 1, "sites": [
        {"path": "core.py", "line": 3, "kind": "calls", "to": "extra.py", "name": HINTED, "resolved_by": "instance-method"}]}},
    "not_indexed": ["extra.py"],
}


class LocalDetailsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = Path(temporary.name) / "code-index"
        self.store.mkdir()

    def test_the_report_is_reduced_by_name_to_what_a_page_lists(self):
        private = "/home/owner/private-checkout"
        write_report(self.store, report(index_path=private + "/codegraph.db", diagnostics=[{"code": "x", "message": private}]))
        answer = local_details(plan(), self.store)
        self.assertEqual(answer, EXPECTED)
        # Nothing else of the report: no digest, no commit, no path of the machine, no key nobody named.
        text = json.dumps(answer)
        for absent in (private, GRAPH, OWNERSHIP, MANIFEST, "c" * 40, "undeclared_pairs", "source_binding", "indexed_at_commit"):
            self.assertNotIn(absent, text)

    def test_an_entry_that_is_no_place_of_this_plan_is_left_out(self):
        good = {"path": "extra.py", "line": 7, "kind": "calls", "to": "core.py", "name": "answer"}
        odd = [
            {**good, "path": "/etc/passwd"}, {**good, "path": "../outside.py"}, {**good, "to": "tests/test_core.py"},
            {**good, "kind": "contains"}, {**good, "line": 0}, {**good, "line": "7"}, {**good, "line": True},
            "extra.py:7", None, {"path": "extra.py"},
            # What a set cannot even be asked for: one such entry once made the whole answer fail, every time.
            {**good, "path": ["extra.py"]}, {**good, "to": {"core.py": 1}}, {**good, "kind": ["calls"]},
        ]
        # A name that could make a line read as something else is not shown: control characters, a
        # right-to-left override, a line separator.
        named = [{**good, "name": "x" * 501}, {**good, "name": "bad\x00name"}, {**good, "name": 7}, {**good, "line": None},
                 {**good, "module": True, "name": "*"}, {**good, "module": "yes"},
                 {**good, "name": "evil\u202eeman"}, {**good, "name": "two\u2028lines"}, {**good, "name": "next\u0085line"}]
        write_report(self.store, report(
            sites={"extra -> core": [*odd, *named], "extra -> absent": [good], "core -> core": [good],
                   "extra->core": [good], "extra -> core -> core": [good], "core -> extra": "many"},
            hints={"core -> extra": {"counts": {"calls": 1, "contains": 4, "imports": 0, "extends": "2", "references": True},
                                     "sites": [{**good, "path": "core.py", "to": "extra.py", "resolved_by": "X Y"}, *odd]},
                   "absent -> core": {"counts": {"calls": 1}, "sites": [good]}, "extra -> core": "none",
                   "core -> absent": {"counts": {}, "sites": []}},
            not_indexed=["extra.py", "extra.py", "ghost.py", 7, "/etc/passwd"]))
        answer = local_details(plan(), self.store)
        self.assertEqual(sorted(answer["sites"]), ["extra -> core"])
        # A name that is no name is dropped and the place stays; a line may be unknown; a whole-module import says so.
        unnamed = {key: value for key, value in good.items() if key != "name"}
        self.assertEqual(answer["sites"]["extra -> core"], {"total": 9, "sites": [
            unnamed, unnamed, unnamed, {**good, "line": None}, {**good, "name": "*", "module": True}, good,
            unnamed, unnamed, unnamed]})
        self.assertEqual(answer["hints"], {"core -> extra": {"counts": {"calls": 1}, "total": 1, "sites": [
            {"path": "core.py", "line": 7, "kind": "calls", "to": "extra.py", "name": "answer", "resolved_by": "other"}]}})
        self.assertEqual(answer["not_indexed"], ["extra.py"])
        # How a hint was matched is the index's word: passed on as the bind passes it, "missing" where the index
        # names none, "other" for what is no plain word.
        hinted = {"path": "core.py", "line": 3, "kind": "calls", "to": "extra.py"}
        write_report(self.store, report(hints={"core -> extra": {"counts": {"calls": 5}, "sites": [
            {**hinted, "resolved_by": resolver} for resolver in ("instance-method", "qualified-name", "Exact_Match", None, "", 7, "a b")]}}))
        self.assertEqual([site["resolved_by"] for site in local_details(plan(), self.store)["hints"]["core -> extra"]["sites"]],
                         ["instance-method", "qualified-name", "Exact_Match", "missing", "other", "other", "other"])

    def test_a_pair_says_how_many_references_it_has_whatever_the_report_lists_of_them(self):
        # The report stops listing places after a limit of its own and says how many it left out. The page then
        # said "1 place" under a relation of three references, and nothing for a pair whose places were all cut.
        place = {"path": "extra.py", "line": 1, "kind": "imports", "to": "core.py", "name": "answer"}
        write_report(self.store, report(sites={"extra -> core": [place]}, sites_left_out=41))
        answer = local_details(plan(), self.store)
        self.assertEqual((answer["sites"]["extra -> core"], answer["left_out"]), ({"total": 3, "sites": [place]}, 41))  # 1 import + 2 calls
        write_report(self.store, report(sites={}, sites_left_out=44))
        self.assertEqual(local_details(plan(), self.store)["sites"], {"extra -> core": {"total": 3, "sites": []}})
        # A hint pair's total is its counts, and never fewer than the places listed.
        write_report(self.store, report(hints={"core -> extra": {"counts": {"calls": 4, "references": 3}, "sites": [
            {"path": "core.py", "line": 3, "kind": "calls", "to": "extra.py"}]}}))
        self.assertEqual(local_details(plan(), self.store)["hints"]["core -> extra"]["total"], 7)
        for odd in (-1, 0, True, "41", None, 10 ** 13):
            write_report(self.store, report(sites_left_out=odd))
            self.assertEqual(local_details(plan(), self.store)["left_out"], 0, odd)

    def test_only_the_report_of_the_plans_own_bind_is_read(self):
        # A report is the bind's of one manifest on one index. Another bind's describes other relations.
        self.assertEqual(local_details(plan(), self.store), {"schema_version": 1, "available": False, "reason": "no_report"})
        write_report(self.store, report(graph_sha256="9" * 64))
        write_report(self.store, report(ownership_sha256="9" * 64), tree="tree-0")
        write_report(self.store, ["not", "a", "report"], name="binding-" + "0" * 16 + ".json")
        (self.store / "tree-1" / ("binding-" + "5" * 16 + ".json")).write_text("{not json")
        write_report(self.store, report(), name="notes.json")           # not a report's name
        write_report(self.store, report(), name="binding-short.json")
        self.assertEqual(local_details(plan(), self.store)["reason"], "no_report")
        # Found by its two digests, whatever the manifest's digest has become since (checks that were added).
        write_report(self.store, report(manifest_sha256="7" * 64), name="binding-" + "7" * 16 + ".json", tree="tree-2")
        self.assertEqual(local_details(plan(), self.store), EXPECTED)
        self.assertEqual(local_details(plan(manifest_sha256="8" * 64), self.store), EXPECTED)

    def test_the_report_named_after_the_plans_manifest_is_read_first_and_only_so_many_are_read(self):
        # A store holds the reports of every bind that was made there. The plan's own is named after its
        # manifest, so it is found whatever else there is; the others are looked at only up to a limit.
        for number in range(5):
            write_report(self.store, report(graph_sha256="%064d" % number), name="binding-%016d.json" % number, tree="tree-0")
        own = write_report(self.store, report(), tree="tree-9")  # sorts after the five by its path
        with patch.object(structure_details, "MAX_REPORTS", 1):
            self.assertEqual(local_details(plan(), self.store), EXPECTED)
            own.rename(own.with_name("binding-" + "f" * 16 + ".json"))  # no longer named after the manifest
            self.assertEqual(local_details(plan(), self.store)["reason"], "no_report")
        self.assertEqual(local_details(plan(), self.store), EXPECTED)  # within the limit, by its digests
        self.assertEqual(len(structure_details.listing(self.store)), 6)
        self.assertEqual(structure_details.listing(None), ())

    def test_a_plan_without_a_block_of_this_version_and_a_place_without_a_store_have_none(self):
        write_report(self.store, report())
        no_block = {"schema_version": 1, "available": False, "reason": "no_block"}
        for understanding in (None, {}, {"schema_version": 1, "provider": "graphify"}, {**block(), "schema_version": True},
                              {**block(), "graph_sha256": "short"}, {**block(), "ownership_sha256": None}, "block"):
            self.assertEqual(local_details(plan(understanding=understanding), self.store), no_block)
        self.assertEqual(local_details(None, self.store), no_block)
        for store in (None, self.store / "absent", self.store / "tree-1" / ("binding-" + MANIFEST[:16] + ".json")):
            self.assertEqual(local_details(plan(), store), {"schema_version": 1, "available": False, "reason": "no_store"})

    @unittest.skipUnless(hasattr(os, "symlink") and hasattr(os, "O_NOFOLLOW"), "needs symbolic links")
    def test_a_report_is_a_regular_file_of_bounded_size(self):
        elsewhere = self.store.parent / "elsewhere.json"
        elsewhere.write_text(json.dumps(report()))
        (self.store / "tree-1").mkdir()
        (self.store / "tree-1" / ("binding-" + MANIFEST[:16] + ".json")).symlink_to(elsewhere)
        self.assertEqual(local_details(plan(), self.store)["reason"], "no_report")  # never through a link
        (self.store / "tree-1" / ("binding-" + MANIFEST[:16] + ".json")).unlink()
        write_report(self.store, report())
        with patch.object(structure_details, "MAX_REPORT_BYTES", 64):
            self.assertEqual(local_details(plan(), self.store)["reason"], "no_report")
        self.assertTrue(local_details(plan(), self.store)["available"])
        # Nor behind a directory that is a link: a tree directory, or the store itself (the bind refuses both).
        real = self.store.parent / "real-tree"
        (self.store / "tree-1").rename(real)
        (self.store / "tree-1").symlink_to(real, target_is_directory=True)
        self.assertEqual(local_details(plan(), self.store)["reason"], "no_report")
        (self.store / "tree-1").unlink()
        real.rename(self.store / "tree-1")
        linked = self.store.parent / "linked-store"
        linked.symlink_to(self.store, target_is_directory=True)
        self.assertEqual((local_details(plan(), linked)["reason"], structure_details.listing(linked)), ("no_report", ()))
        self.assertTrue(local_details(plan(), self.store)["available"])

    def test_the_places_of_a_pair_are_cut_until_the_answer_fits(self):
        place = {"path": "extra.py", "line": 1, "kind": "calls", "to": "core.py", "name": "answer"}
        write_report(self.store, report(sites={"extra -> core": [{**place, "line": line} for line in range(1, 201)]}))
        whole = local_details(plan(), self.store)
        self.assertEqual((whole["sites_per_pair"], whole["sites"]["extra -> core"]["total"], len(whole["sites"]["extra -> core"]["sites"])),
                         (50, 200, 50))
        with patch.object(structure_details, "MAX_ANSWER_BYTES", 2000):
            cut = local_details(plan(), self.store)
        self.assertLessEqual(len(json.dumps(cut).encode()), 2000)
        self.assertEqual((cut["sites_per_pair"], cut["sites"]["extra -> core"]["total"]), (12, 200))  # 50, 25, 12
        self.assertEqual([site["line"] for site in cut["sites"]["extra -> core"]["sites"]], list(range(1, 13)))  # the first, in order
        with patch.object(structure_details, "MAX_ANSWER_BYTES", 40):  # not even the pairs alone
            self.assertEqual(local_details(plan(), self.store), {"schema_version": 1, "available": False, "reason": "too_large"})


class StructureRouteTests(unittest.TestCase):
    """The route of the review service, and the two ways a public visitor could try to reach it."""

    def setUp(self):
        fixtures.ReviewHTTPTests.setUp(self)
        # The plan of a bound manifest: the block where a plan has it. (The fixture's manifest is not bound: the
        # block is written here by hand, in the bind's format, with the fixture's two capabilities, into the plan
        # the controller holds; what it hands out is a copy.)
        # A block is exactly its keys. Should one ever hold a place or a hint pair all the same, the page a
        # visitor is served must not: both are planted here, for the public view to leave out.
        planted = {**block(), "sites": {"extra -> core": [{"path": "extra.py", "line": 7, "name": SYMBOL}]},
                   "hints": {"core -> extra": {"sites": [{"name": HINTED, "resolved_by": "instance-method"}]}}}
        self.controller._plan["understanding"] = planted
        self.controller._plan["manifest"]["understanding"] = json.loads(json.dumps(planted))
        self.store = self.state / "code-index"
        write_report(self.store, report(manifest_sha256=self.controller.plan["manifest_sha256"]),
                     name="binding-" + self.controller.plan["manifest_sha256"][:16] + ".json")
        output = self.base / "review.html"
        write_capability_view(_public_plan(self.controller.plan), output, execution={
            "mode": "api", "submit_url": "/api/jobs", "operation_contract_digest": self.controller.operation_contract_digest})
        self.document = output.read_bytes()
        self.private = ReviewServer(self.controller, auth_token=self.secret, document=self.document, store=self.store)
        self.serve(self.private)
        code, _, headers = self.get(self.private, "/?key=" + self.private.page_key)
        self.assertEqual(code, 200)
        self.cookie = headers["Set-Cookie"].split(";", 1)[0]

    def serve(self, server):
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def get(self, server, path, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=15)
        try:
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            return response.status, response.read(), dict(response.headers)
        finally:
            connection.close()

    def test_the_reviews_own_page_is_told_the_places_the_hints_and_the_unindexed_files(self):
        code, raw, headers = self.get(self.private, STRUCTURE_ROUTE, Cookie=self.cookie)
        self.assertEqual((code, json.loads(raw)), (200, EXPECTED))
        self.assertEqual(headers["Cache-Control"], "no-store")
        # Asked by the page itself (same origin, as a browser says it), and again: the same answer, worked out once.
        origin = "http://127.0.0.1:%d" % self.private.server_port
        with patch.object(structure_details, "local_details", side_effect=AssertionError("worked out twice")):
            for headers in ({"Origin": origin}, {"Sec-Fetch-Site": "same-origin"}, {"Sec-Fetch-Site": "none"}):
                self.assertEqual(json.loads(self.get(self.private, STRUCTURE_ROUTE, Cookie=self.cookie, **headers)[1]), EXPECTED)

    def test_nobody_but_the_page_on_this_machine_is_answered(self):
        token = "Bearer " + self.secret
        refused = [
            ({}, 401),                                                                   # no cookie: any process on the machine
            ({"Cookie": self.private.cookie_name + "=guessed"}, 401),
            ({"Authorization": token}, 403),                                             # the service's token: the owner's clients
            ({"Authorization": token, public_review.VISITOR: "1"}, 403),                 # what a public gateway brings
            ({"Authorization": token, "Cookie": self.cookie}, 403),                      # a token is refused whoever holds the cookie
            ({"Cookie": self.cookie, "Origin": "https://attacker.example"}, 403),        # another site's page
            ({"Cookie": self.cookie, "X-Forwarded-For": "203.0.113.7"}, 403),            # forwarded: not this machine's own request
            ({"Cookie": self.cookie, "Host": "review.example.test"}, 403),
            # A page on another port of this machine is the same site to the cookie: its request brings the
            # cookie and, sent "no-cors" or as a script, no Origin. The browser says what the request is.
            ({"Cookie": self.cookie, "Sec-Fetch-Site": "same-site"}, 403),
            ({"Cookie": self.cookie, "Sec-Fetch-Site": "cross-site"}, 403),
            ({"Cookie": self.cookie, "Sec-Fetch-Site": "same-origin", "Origin": "http://127.0.0.1:1"}, 403),
        ]
        with patch.object(ReviewServer, "structure", side_effect=AssertionError("answered")):
            for headers, expected in refused:
                with self.subTest(headers=sorted(headers)):
                    code, raw, _ = self.get(self.private, STRUCTURE_ROUTE, **headers)
                    self.assertEqual(code, expected, raw)
                    self.assertNotIn(SYMBOL.encode(), raw)
            # An Origin of the page's own followed by another one is not the page's own.
            connection = http.client.HTTPConnection("127.0.0.1", self.private.server_port, timeout=15)
            self.addCleanup(connection.close)
            connection.putrequest("GET", STRUCTURE_ROUTE)
            for name, value in (("Cookie", self.cookie), ("Origin", "http://127.0.0.1:%d" % self.private.server_port),
                                ("Origin", "https://attacker.example")):
                connection.putheader(name, value)
            connection.endheaders()
            self.assertEqual(connection.getresponse().status, 403)
            # No other spelling of the route is one.
            for path in (STRUCTURE_ROUTE + "/", STRUCTURE_ROUTE + "?pair=extra", "/api/structure/extra", "/structure"):
                self.assertIn(self.get(self.private, path, Cookie=self.cookie)[0], (401, 404), path)
        # A service without a page has no such route, with its token or without.
        api_only = ReviewServer(self.controller, api_only=True, auth_token=self.secret, store=self.store)
        self.serve(api_only)
        self.assertEqual(self.get(api_only, STRUCTURE_ROUTE, Authorization=token)[0], 404)
        self.assertEqual(self.get(api_only, STRUCTURE_ROUTE)[0], 401)

    def test_a_review_without_a_report_says_so_and_looks_again_when_asked_again(self):
        bare = ReviewServer(self.controller, auth_token=self.secret, document=self.document, store=self.base / "no-store")
        self.serve(bare)
        cookie = self.get(bare, "/?key=" + bare.page_key)[2]["Set-Cookie"].split(";", 1)[0]
        self.assertEqual(json.loads(self.get(bare, STRUCTURE_ROUTE, Cookie=cookie)[1]),
                         {"schema_version": 1, "available": False, "reason": "no_store"})
        none = ReviewServer(self.controller, auth_token=self.secret, document=self.document)
        self.serve(none)
        cookie = self.get(none, "/?key=" + none.page_key)[2]["Set-Cookie"].split(";", 1)[0]
        self.assertEqual(json.loads(self.get(none, STRUCTURE_ROUTE, Cookie=cookie)[1])["reason"], "no_store")
        # An answer without places is kept only while the store holds the same report files: a page that is
        # loaded again does not make the service read every report again, and a report written later is found.
        late = self.base / "late-store"
        write_report(late, report(graph_sha256="9" * 64), name="binding-" + "9" * 16 + ".json")
        waiting = ReviewServer(self.controller, auth_token=self.secret, document=self.document, store=late)
        self.serve(waiting)
        cookie = self.get(waiting, "/?key=" + waiting.page_key)[2]["Set-Cookie"].split(";", 1)[0]
        missing = {"schema_version": 1, "available": False, "reason": "no_report"}
        self.assertEqual(json.loads(self.get(waiting, STRUCTURE_ROUTE, Cookie=cookie)[1]), missing)
        with patch.object(structure_details, "local_details", side_effect=AssertionError("read again")):
            self.assertEqual(json.loads(self.get(waiting, STRUCTURE_ROUTE, Cookie=cookie)[1]), missing)
        write_report(late, report())
        self.assertEqual(json.loads(self.get(waiting, STRUCTURE_ROUTE, Cookie=cookie)[1]), EXPECTED)
        # What cannot be read is an answer without details, never a broken page.
        with patch.object(ReviewServer, "structure", side_effect=OSError("disk")), patch("traceback.print_exc"):
            code, raw, _ = self.get(self.private, STRUCTURE_ROUTE, Cookie=self.cookie)
        self.assertEqual((code, json.loads(raw)), (503, {"error": "Structure details are not available"}))

    def test_a_public_reviews_gateway_never_carries_a_place_a_symbol_or_a_hint(self):
        gateway = public_review.PublicReviewServer(self.private.url, self.secret, self.document,
            origin="https://review.example.test", manifest_sha256=self.controller.plan["manifest_sha256"],
            operation_contract_digest=self.controller.operation_contract_digest, state_path=self.base / "public-jobs.json")
        self.serve(gateway)
        public = {"Host": "review.example.test"}
        code, page, headers = self.get(gateway, "/", **public)
        self.assertEqual(code, 200)
        session = headers["Set-Cookie"].split(";", 1)[0]
        asked = []
        forward = gateway.upstream
        gateway.upstream = lambda path, *rest, **more: asked.append(path) or forward(path, *rest, **more)
        with patch.object(ReviewServer, "structure", side_effect=AssertionError("the private service was asked")):
            for headers in ({}, {"Cookie": session}, {"Cookie": session, "Origin": "https://review.example.test"},
                            {"Cookie": self.cookie}, {"Authorization": "Bearer " + self.secret}):
                with self.subTest(headers=sorted(headers)):
                    code, raw, _ = self.get(gateway, STRUCTURE_ROUTE, **public, **headers)
                    self.assertEqual((code, json.loads(raw)), (404, {"error": "Route not found"}))
        self.assertEqual(asked, [], "the gateway forwarded a route it does not name")
        # The routes it does forward still are (the health route answers), and carry nothing of the report.
        code, health, _ = self.get(gateway, "/api/health", **public, Cookie=session)
        self.assertEqual((code, asked), (200, ["/api/health"]))
        # The page a visitor is served is the review's own page: the public view of the plan. It has the
        # relation's counts, and no place, no symbol of a place and no hint pair: not the ones planted in the
        # plan's block (the private plan holds them: the view is what leaves them out), not the report's.
        self.assertEqual(page, self.document)
        self.assertIn(SYMBOL, json.dumps(self.controller.plan))
        for secret in (SYMBOL, HINTED, "instance-method", GRAPH, OWNERSHIP):
            self.assertNotIn(secret.encode(), page + health, secret)
        data = json.dumps(_public_plan(self.controller.plan))
        for key in ('"sites"', '"hints"', '"not_indexed"', '"resolved_by"'):
            self.assertNotIn(key, data, key)
        shown = _public_plan(self.controller.plan)["understanding"]
        self.assertEqual(shown["relations"], [{"source": "extra", "target": "core", "kind": "related", "evidence": "extracted",
                                               "counts": {"imports": 1, "calls": 2}, "from_init": 0, "modules": 0}])
        self.assertEqual(sorted(shown), ["behavior_verified", "coverage", "diagnostic_count", "nodes", "provider", "relations",
                                         "review_status", "schema_version", "tool"])
        # What the gateway names is what it named before this route existed.
        self.assertEqual(public_review.JOB_ROUTE.pattern, r"/api/jobs/([a-f0-9]{32})(?:/(cancel|resume|cleanup))?\Z")
        self.assertIsNone(public_review.JOB_ROUTE.fullmatch(STRUCTURE_ROUTE))


# --- the scope check's findings -----------------------------------------------------------------------------------

SCOPE_SYMBOL = "Visualizer::overlay_scope_symbol"  # what a finding names: on the owner's page, never on a public one
REMEDY = "words-of-a-remedy-that-no-page-shows"
STATE = "/home/owner/private-state"


def scope_report(**changes):
    """The report of a scope check as scope_check.py writes it, for a plan of the capabilities core
    and extra with extra left out. Written by hand in the report's format: no check is made."""
    pair = {"source": "core.py", "target": "extra.py", "source_capabilities": ["core"], "target_capabilities": ["extra"],
            "evidence": ["import_table", "index"]}
    return {
        "schema_version": 1, "operation": "scope_check", "manifest_sha256": MANIFEST, "index": "read",
        "selection": {"kept": 1, "removed": 1, "files_in_candidate": 1, "files_left_out": 1, "carried_files": 0},
        "sources": {"import_table": {"references": 3}, "index": {"references": 5, "fact_references": 4, "inventory_files_not_indexed": 0}},
        "excluded": ["extra"], "locked": [], "without_index": {"missing": [], "reduced": []},
        "kept_uses_removed": [{**pair, "site_count": 3, "sites": [
            {"by": "import_table", "kind": "imports", "line": 2, "name": "extra import optional"},
            {"by": "import", "kind": "calls", "line": 3, "name": "optional", "to": SCOPE_SYMBOL}]}],
        "init_imports_removed_module": [{**pair, "source": "pkg/__init__.py", "lines": [4, 9]}],
        "init_reexports_removed": [{**pair, "source": "pkg/__init__.py", "star": True, "lines": [5], "name_count": 2,
                                    "names": ["optional", "Extra"]}],
        "runs_at_import": [{"source": "pkg/__init__.py", "lines": [1], "target": "core.py", "form": "whole", "star": False, "calls": 2, "registrations": 1,
                            "modules": [{"file": "core.py", "call_count": 2, "registrations": 1, "calls": [
                                {"line": 12, "name": "REGISTRY.register", "registration": True}, {"line": 14, "name": "setup"}]}]}],
        "undeclared_dependencies": [{"from": "core", "to": "extra", "evidence": ["import_table"], "file_pairs": 1, "site_count": 1,
                                     "sites": [{"source": "core.py", "target": "extra.py", "line": 2, "kind": "imports", "name": "optional"}]}],
        "interface_gaps": [{"capability": "extra", "surface": "external", "symbol_count": 1, "symbols": [
            {"file": "extra.py", "symbol": "hidden_helper", "kind": "function", "used_by": ["core"], "uses": 2}]}],
        "hints": [{**pair, "site_count": 1, "also_fact": True, "sites": [
            {"by": "exact-match", "confidence": 0.4, "kind": "calls", "line": 8, "name": "update", "to": HINTED}]}],
        "unreachable_resources": {"seal_read": True, "files": [
            {"path": "configs/base.yaml", "named_as": ["name"], "named_by_count": 1, "named_by": [{"as": "name", "file": "core.py", "kind": "source"}]},
            {"path": "configs/unused.yaml"}]},
        "readiness": {"status": "run",
                      "main": {"status": "blocked", "refuses_submission": True, "notes": [REMEDY],
                               "issues": [{"code": "unmapped_check", "check": "answer", "capabilities": ["core"]}]},
                      "draft": {"status": "ready", "refuses_submission": False, "notes": [], "issues": []}},
        "bind_missing": {"holds": True, "state": "unbound", "detail": STATE + "/code-index"},
        "remedies": {"kept_uses_removed": REMEDY},
        "counts": {
            "kept_uses_removed": {"pairs": 1, "guarded_pairs": 0, "sites": 3}, "init_imports_removed_module": {"imports": 2},
            "init_reexports_removed": {"pairs": 1}, "runs_at_import": {"imports": 1, "with_registrations": 1, "calls": 2},
            "undeclared_dependencies": {"pairs": 1}, "interface_gaps": {"capabilities": 1, "symbols": 1},
            "hints": {"pairs": 1, "pairs_without_fact": 0}, "unreachable_resources": {"files": 2, "named": 1, "named_by_name": 1},
            "readiness": {"status": "run", "main": "blocked", "draft": "ready"}, "bind_missing": {"holds": True},
        },
        **changes,
    }


def marked_report():
    """scope_report() with the marks the check puts on a finding: one use that is not guarded between two
    that are (the report's order is by file), an import by names that runs its module, and a pair of
    undeclared dependencies that is nothing but a re-export, listed both ways."""
    pair = scope_report()["kept_uses_removed"][0]
    site = {"by": "import_table", "kind": "imports", "line": 3, "name": "fancy"}
    report = scope_report(
        kept_uses_removed=[
            {**pair, "target": "a_fancy.py", "guarded": True, "site_count": 2, "sites": [
                {**site, "guarded": "import_error"}, {"by": "import", "kind": "calls", "line": 24, "name": "go", "guarded": "import_error"}]},
            {**pair, "target": "b_needed.py", "site_count": 2, "sites": [{**site, "line": 8, "name": "needed"},
                                                                         {**site, "line": 9, "name": "needed", "guarded": "type_checking"}]},
            {**pair, "target": "c_types.py", "guarded": True, "site_count": 1, "sites": [{**site, "line": 7, "name": "T", "guarded": "type_checking"}]}],
        runs_at_import=[{**scope_report()["runs_at_import"][0], "form": "names"}],
        undeclared_dependencies=[{**scope_report()["undeclared_dependencies"][0], "init_only": True, "mutual": True},
                                 {**scope_report()["undeclared_dependencies"][0], "from": "extra", "to": "core", "mutual": True}])
    report["counts"]["kept_uses_removed"] = {"pairs": 1, "guarded_pairs": 2, "sites": 2}
    report["counts"]["undeclared_dependencies"] = {"pairs": 2}
    return report


# Every word a mark of a finding says, and its key where a key says it: on the owner's page, never on a public one.
MARKS = ("import_error", "type_checking", "init_only", "mutual", '"form"', '"guarded"', "a_fancy.py", "c_types.py")

BETWEEN = {"source": "core.py", "target": "extra.py", "source_capabilities": ["core"], "target_capabilities": ["extra"]}
FINDINGS = {
    "mode": "block", "index": "read",
    "classes": {
        "kept_uses_removed": {"count": 1, "guarded": 0, "entries": [{**BETWEEN, "total": 3, "places": [
            {"line": 2, "kind": "imports", "name": "extra import optional"}, {"line": 3, "kind": "calls", "name": SCOPE_SYMBOL}]}]},
        "init_imports_removed_module": {"count": 1, "entries": [{**BETWEEN, "source": "pkg/__init__.py", "total": 2, "places": [
            {"line": 4, "kind": "imports", "note": "whole_module"}, {"line": 9, "kind": "imports", "note": "whole_module"}]}]},
        "init_reexports_removed": {"count": 1, "entries": [{**BETWEEN, "source": "pkg/__init__.py", "total": 2,
                                                            "places": [{"line": 5, "kind": "imports"}], "names": ["optional", "Extra"], "star": True}]},
        "runs_at_import": {"count": 1, "entries": [{"source": "pkg/__init__.py", "target": "core.py", "source_capabilities": [],
                                                    "target_capabilities": [], "total": 2, "registrations": 1, "form": "whole", "places": [
            {"file": "core.py", "line": 12, "name": "REGISTRY.register", "note": "registration"}, {"file": "core.py", "line": 14, "name": "setup"}]}]},
        "undeclared_dependencies": {"count": 1, "entries": [{"source_capabilities": ["core"], "target_capabilities": ["extra"], "total": 1, "places": [
            {"file": "core.py", "to": "extra.py", "line": 2, "kind": "imports", "name": "optional"}]}]},
        "interface_gaps": {"count": 1, "entries": [{"source_capabilities": ["extra"], "total": 1, "places": [
            {"file": "extra.py", "name": "hidden_helper", "note": "function", "capabilities": ["core"], "uses": 2}]}]},
        "hints": {"count": 1, "entries": [{**BETWEEN, "total": 1, "also_fact": True, "places": [
            {"line": 8, "kind": "calls", "name": HINTED, "note": "exact-match"}]}]},
        "unreachable_resources": {"count": 1, "files": 2, "entries": [{"source": "configs/base.yaml", "total": 1,
                                                                       "places": [{"file": "core.py", "note": "name"}]}]},
    },
    "readiness": {"status": "run",
                  "main": {"status": "blocked", "refuses_submission": True, "total": 1,
                           "issues": [{"note": "unmapped_check", "name": "answer", "capabilities": ["core"]}]},
                  "draft": {"status": "ready", "refuses_submission": False, "total": 0, "issues": []}},
    "bind_missing": {"holds": True, "state": "unbound"},
}


class ScopeFindingsTests(unittest.TestCase):
    """What a review's own page is told of the scope check the review made: its findings, reduced by name."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def record(self, value, mode="block", name="scope-check.json"):
        path = self.base / name
        path.write_text(json.dumps({"mode": mode, "report": value} if mode is not None else value), encoding="utf-8")
        return path

    def findings(self, value, **more):
        return structure_details.scope_findings(self.record(value, **more), plan())

    def test_the_findings_are_reduced_by_name_to_what_a_page_lists(self):
        # Before: a review kept the whole report in its own directory and its page had one line of counts.
        told = self.findings(scope_report())
        self.assertEqual(told, FINDINGS)
        # Nothing of what the report says besides its findings: the words of a remedy, a path of the state, a
        # digest, what the check was made of.
        for private in (REMEDY, STATE, MANIFEST, '"sources"', '"selection"', '"remedies"', '"evidence"', '"confidence"', '"surface"'):
            self.assertNotIn(private, json.dumps(told), private)
        # The switch is the review's: one of two words, or nothing.
        self.assertEqual(self.findings(scope_report(), mode="report")["mode"], "report")
        self.assertIsNone(self.findings({"mode": STATE, "report": scope_report()}, mode=None)["mode"])
        # A check made without an index says so; a review whose manifest is bound says that.
        told = self.findings(scope_report(index="none", bind_missing={"holds": False, "state": "bound"}, readiness={"status": "not_run"}))
        self.assertEqual((told["index"], told["bind_missing"], told["readiness"]), ("none", {"holds": False, "state": "bound"}, {"status": "not_run"}))

    def test_an_entry_that_is_no_finding_of_this_plan_is_left_out(self):
        bidi = "safe‮gnp.exe"
        pair = scope_report()["kept_uses_removed"][0]
        value = scope_report(
            kept_uses_removed=[
                {**pair, "source": "/etc/passwd"},                 # no path of the repository
                {**pair, "target": "../outside.py"},
                {**pair, "source": bidi + ".py"},                   # a name that could make a line read as another
                {**pair, "target": None}, "core.py -> extra.py", None,
                {**pair, "source_capabilities": ["core", "absent", 7], "target_capabilities": "extra", "site_count": "many", "sites": [
                    {"kind": "calls", "line": 0, "name": "x" * 301},     # no line, no name: nothing to say
                    {"kind": "calls " + STATE, "line": True, "name": bidi},
                    {"kind": "calls", "line": 7, "name": "kept", "to": bidi},  # the index's name is unusable: the statement's stands
                    "core.py:7", None]}],
            init_imports_removed_module={"core.py": [1]},          # no list of findings
            init_reexports_removed=[{**pair, "lines": "5", "names": ["good", bidi, 7, ""], "name_count": -1, "star": "yes"}],
            runs_at_import=[{"source": "core.py", "target": "extra.py", "calls": 1, "registrations": 0,
                             "modules": [None, {"file": STATE + "/core.py", "calls": [
                                 {"line": 3, "name": "setup"}, None, {"line": 4, "name": bidi}, {"name": bidi}, {"registration": True}]},
                                         {"calls": "none"}, {"file": "core.py", "calls": [{"line": "9"}]}]}],
            undeclared_dependencies=[{"from": "core", "to": "absent", "sites": []}, {"from": ["core"], "to": "extra"},
                                     {"from": "extra", "to": "core", "site_count": 2, "sites": [
                                         {"source": "/abs/core.py", "target": "core.py", "line": 4, "kind": "imports", "name": "answer"},
                                         {"source": "extra.py", "target": STATE + "/core.py", "line": 5, "kind": "imports", "name": bidi},
                                         {"target": "core.py", "kind": "imports"}]}],
            interface_gaps=[{"capability": "absent", "symbols": [{"file": "core.py", "symbol": "helper"}]},
                            {"capability": "core", "symbol_count": 3, "symbols": [
                                {"file": "core.py", "symbol": bidi}, {"file": "/abs.py", "symbol": "helper", "kind": 7, "used_by": ["absent"], "uses": 0}, 7]}],
            hints=[{**pair, "sites": [{"kind": "calls", "line": 8, "name": "update"}, {"by": "A guess; " + STATE, "kind": "calls", "line": 9, "name": "update"}]}],
            unreachable_resources={"seal_read": True, "files": [
                {"path": "/abs/base.yaml", "named_by": [{"file": "core.py", "as": "name"}]},
                {"path": "configs/base.yaml", "named_by": [{"file": "/abs/core.py", "as": "name"}, {"file": "core.py", "as": "A " + STATE}, None],
                 "named_by_count": 5},
                {"path": "configs/unnamed.yaml", "named_by": []}, "configs/text.yaml"]},
            readiness={"status": "run for " + STATE, "main": {"status": 7, "refuses_submission": "yes", "issues": [
                {"code": "unmapped_check", "check": bidi, "capabilities": ["absent"]}, {"code": STATE}, None]}, "draft": "ready"},
            bind_missing=[True])
        told = self.findings(value)
        self.assertEqual(told["classes"]["kept_uses_removed"], {"count": 1, "guarded": 0, "entries": [{
            "source": "core.py", "target": "extra.py", "source_capabilities": ["core"], "target_capabilities": [], "total": 0,
            "places": [{"line": 7, "kind": "calls", "name": "kept"}]}]})  # a kind alone is no place
        self.assertEqual(told["classes"]["init_imports_removed_module"], {"count": 0, "entries": []})
        self.assertEqual(told["classes"]["init_reexports_removed"]["entries"], [{**BETWEEN, "total": 0, "places": [], "names": ["good"]}])
        self.assertEqual(told["classes"]["runs_at_import"]["entries"], [{
            "source": "core.py", "target": "extra.py", "source_capabilities": [], "target_capabilities": [], "total": 1, "registrations": 0,
            "places": [{"line": 3, "name": "setup"}, {"line": 4}]}])  # a name that is no plain text is not passed on; a file alone is no call
        self.assertEqual(told["classes"]["undeclared_dependencies"], {"count": 1, "entries": [{
            "source_capabilities": ["extra"], "target_capabilities": ["core"], "total": 2,
            "places": [{"to": "core.py", "line": 4, "kind": "imports", "name": "answer"}, {"file": "extra.py", "line": 5, "kind": "imports"}]}]})
        self.assertEqual(told["classes"]["interface_gaps"], {"count": 1, "entries": [{
            "source_capabilities": ["core"], "total": 3, "places": [{"name": "helper"}]}]})
        self.assertEqual(told["classes"]["hints"]["entries"][0]["places"], [
            {"line": 8, "kind": "calls", "name": "update", "note": "missing"}, {"line": 9, "kind": "calls", "name": "update", "note": "other"}])
        self.assertEqual(told["classes"]["unreachable_resources"], {"count": 1, "files": 4, "entries": [
            {"source": "configs/base.yaml", "total": 5, "places": [{"file": "core.py"}]}]})
        self.assertEqual(told["readiness"], {"status": "not_run", "main": {"status": "unknown", "refuses_submission": False, "total": 1,
                                                                           "issues": [{"note": "unmapped_check"}]}})
        self.assertEqual(told["bind_missing"], {"holds": False, "state": "unknown"})
        self.assertNotIn(STATE, json.dumps(told))
        self.assertNotIn("‮", json.dumps(told, ensure_ascii=False))

    def test_a_review_without_a_record_it_can_read_has_no_findings(self):
        self.assertIsNone(structure_details.scope_findings(None, plan()))
        self.assertIsNone(structure_details.scope_findings(self.base / "absent.json", plan()))
        # A check that could not be made has a record and no findings (the page says that it could not be made).
        self.assertIsNone(self.findings({"schema_version": 1, "operation": "scope_check", "status": "unavailable", "reason": "ValueError"}))
        for name, value in (("another operation", scope_report(operation="capability_plan")), ("no counts", scope_report(counts=None)),
                            ("no report", {"mode": "block"}), ("a report that is no object", {"mode": "block", "report": [scope_report()]})):
            with self.subTest(name):
                path = self.record(value, mode=None if name.startswith(("no report", "a report")) else "block")
                self.assertIsNone(structure_details.scope_findings(path, plan()))
        (self.base / "list.json").write_text("[]")
        (self.base / "broken.json").write_text("{")
        (self.base / "directory.json").mkdir()
        os.symlink(self.record(scope_report()), self.base / "link.json")  # a link to a record is not the review's record
        for name in ("list.json", "broken.json", "directory.json", "link.json"):
            with self.subTest(name):
                self.assertIsNone(structure_details.scope_findings(self.base / name, plan()))

    def test_the_marks_of_a_finding_are_passed_on_and_the_uses_that_can_refuse_come_first(self):
        # Before: a guarded finding was listed like any other, and the page could not say that it holds no
        # submission back; the form of an import and the two marks of an undeclared dependency were dropped.
        told = self.findings(marked_report())
        uses = told["classes"]["kept_uses_removed"]
        self.assertEqual((uses["count"], uses["guarded"]), (3, 2))
        # The use that can hold a submission back first; a site's mark says how its import is guarded, also
        # on a site that is no import and on a site of a finding that is not guarded as a whole.
        self.assertEqual([(entry["target"], entry.get("guarded"), [(place["line"], place["kind"], place.get("guarded")) for place in entry["places"]])
                          for entry in uses["entries"]], [
            ("b_needed.py", None, [(8, "imports", None), (9, "imports", "type_checking")]),
            ("a_fancy.py", True, [(3, "imports", "import_error"), (24, "calls", "import_error")]),
            ("c_types.py", True, [(7, "imports", "type_checking")])])
        self.assertEqual([entry["form"] for entry in told["classes"]["runs_at_import"]["entries"]], ["names"])
        self.assertEqual([(entry["source_capabilities"], entry.get("init_only"), entry.get("mutual"))
                          for entry in told["classes"]["undeclared_dependencies"]["entries"]], [(["core"], True, True), (["extra"], None, True)])
        # The lists of words are the check's own.
        from nanolize import scope_check
        self.assertEqual(structure_details._FORMS, scope_check.FORMS)

    def test_a_mark_that_is_not_the_checks_own_word_is_no_mark(self):
        pair, run, need = (scope_report()[name][0] for name in ("kept_uses_removed", "runs_at_import", "undeclared_dependencies"))
        site = {"by": "import", "kind": "imports", "line": 3, "name": "fancy"}
        bidi = "import_error‮"
        odd = ("yes", 1, STATE, ["import_error"], {"guarded": True}, None, False, bidi, "Import_Error", "import-error")
        told = self.findings(scope_report(
            kept_uses_removed=[{**pair, "target": "file_%d.py" % number, "guarded": value, "site_count": 1, "sites": [{**site, "guarded": value}]}
                               for number, value in enumerate(odd)] + [{**pair, "target": "true.py", "sites": [{**site, "guarded": True}]}],
            runs_at_import=[{**run, "form": value} for value in (*odd, True, "module", "Whole")] + [{key: value for key, value in run.items() if key != "form"}],
            undeclared_dependencies=[{**need, "init_only": value, "mutual": value} for value in odd],
            # A mark belongs to its class: a hint is never guarded, a use has no form, a module that runs is no pair.
            hints=[{**pair, "guarded": True, "form": "whole", "init_only": True, "sites": [{"kind": "calls", "line": 8, "name": "update", "guarded": "import_error"}]}],
            init_imports_removed_module=[{**pair, "source": "pkg/__init__.py", "lines": [4], "guarded": True, "form": "whole", "mutual": True}],
            init_reexports_removed=[{**pair, "source": "pkg/__init__.py", "lines": [5], "names": ["optional"], "guarded": True, "form": "star", "init_only": True}],
            interface_gaps=[{"capability": "extra", "symbol_count": 1, "guarded": True, "form": "names", "symbols": [
                {"file": "extra.py", "symbol": "hidden_helper", "guarded": "import_error"}]}]))
        uses = told["classes"]["kept_uses_removed"]
        self.assertEqual((uses["count"], uses["guarded"]), (len(odd) + 1, 0))
        text = json.dumps(told, ensure_ascii=False)
        for word in ("guarded\"", "\"form\"", "init_only", "mutual", "import_error", "Import_Error", "import-error", STATE, "‮"):
            self.assertNotIn(word, text.replace('"guarded": 0', ""), word)
        # Many findings, the guarded ones first in the report (it is sorted by file): the page's list has every
        # use that can refuse, and counts the guarded ones over all the findings, listed or not.
        many = self.findings(scope_report(kept_uses_removed=[
            {**pair, "target": "file_%03d.py" % number, **({"guarded": True} if number < 35 else {}), "site_count": 1, "sites": [site]}
            for number in range(60)]))["classes"]["kept_uses_removed"]
        self.assertEqual((many["count"], many["guarded"], len(many["entries"])), (60, 35, structure_details.SCOPE_ENTRIES))
        self.assertEqual([entry["target"] for entry in many["entries"] if not entry.get("guarded")], ["file_%03d.py" % number for number in range(35, 60)])
        self.assertEqual([entry["target"] for entry in many["entries"][25:]], ["file_%03d.py" % number for number in range(15)])
        # An answer that has to be cut keeps the count of the guarded ones, as it keeps every count.
        with patch.object(structure_details, "MAX_SCOPE_BYTES", 2000):
            cut = self.findings(scope_report(kept_uses_removed=[
                {**pair, "target": "file_%03d.py" % number, "guarded": True, "site_count": 1, "sites": [site]} for number in range(60)]))
        self.assertEqual((cut["classes"]["kept_uses_removed"]["count"], cut["classes"]["kept_uses_removed"]["guarded"],
                          len(cut["classes"]["kept_uses_removed"]["entries"])), (60, 60, 0))

    def test_only_so_many_findings_and_places_are_listed_and_the_answer_is_bounded(self):
        pair = scope_report()["kept_uses_removed"][0]
        site = {"by": "import", "kind": "calls", "line": 3, "name": "optional"}
        many = scope_report(
            kept_uses_removed=[{**pair, "source": "pkg/file_%03d.py" % number, "site_count": 90, "sites": [{**site, "line": line} for line in range(1, 31)]}
                               for number in range(60)],
            init_reexports_removed=[{**pair, "lines": [1], "name_count": 45, "names": ["name_%02d" % number for number in range(45)]}],
            readiness={"status": "run", "main": {"status": "blocked", "refuses_submission": True,
                                                  "issues": [{"code": "unmapped_check", "check": "check-%d" % number} for number in range(70)]}})
        told = self.findings(many)
        kept = told["classes"]["kept_uses_removed"]
        self.assertEqual((kept["count"], len(kept["entries"])), (60, structure_details.SCOPE_ENTRIES))
        self.assertEqual([(entry["total"], len(entry["places"])) for entry in kept["entries"]], [(90, structure_details.SCOPE_PLACES)] * 40)
        self.assertEqual(kept["entries"][0]["places"][-1], {"line": 20, "kind": "calls", "name": "optional"})
        self.assertEqual([(entry["total"], len(entry["names"])) for entry in told["classes"]["init_reexports_removed"]["entries"]], [(45, 20)])
        self.assertEqual((told["readiness"]["main"]["total"], len(told["readiness"]["main"]["issues"])), (70, structure_details.SCOPE_ENTRIES))
        # An answer that would be larger than a page is sent loses places first, then findings; never a count.
        whole = len(json.dumps(told).encode())
        sizes = []
        for limit in (whole - 1, whole // 3, whole // 5, whole // 10, whole // 50):
            with patch.object(structure_details, "MAX_SCOPE_BYTES", limit):
                cut = self.findings(many)
            entries = cut["classes"]["kept_uses_removed"]["entries"]
            sizes.append((len(entries), len(entries[0]["places"]) if entries else 0, len(cut["readiness"]["main"]["issues"])))
            self.assertEqual((cut["classes"]["kept_uses_removed"]["count"], cut["classes"]["unreachable_resources"]["files"],
                              cut["readiness"]["main"]["total"]), (60, 2, 70))
            self.assertLessEqual(len(json.dumps(cut).encode()), limit)
        self.assertEqual(sizes, [(40, 8, 40), (40, 2, 40), (40, 0, 40), (8, 0, 8), (0, 0, 0)])


class RealScopeFindingsTests(unittest.TestCase):
    """The same, of a report the scope check really makes: the names the page's list reads are the check's."""

    project, planned, index = (checks.SmallProjectTests.project, checks.SmallProjectTests.planned, checks.SmallProjectTests.index)

    def test_a_real_checks_marks_are_on_the_owners_list_and_the_shared_view_has_the_count_alone(self):
        from nanolize import run_dashboard, scope_check
        from nanolize.public_view import _public_scope_check
        root = self.project({
            "pkg/__init__.py": "from .heads import Head\nfrom .first import one\n",
            "pkg/registry.py": "def register(name):\n    return name\n",
            "pkg/core.py": ("from typing import TYPE_CHECKING\n"                                    # 1
                            "try:\n    from . import fancy\nexcept ImportError:\n    fancy = None\n"  # 2-5
                            "if TYPE_CHECKING:\n    from .typing_only import T\n"                   # 6-7
                            "from . import needed\n"                                                # 8
                            "\n\ndef run():\n    return needed.go() if fancy is None else fancy.go()\n"),  # 11-12
            "pkg/heads.py": "from .registry import register\n\n\nregister('head')\n\n\nclass Head:\n    pass\n",
            "pkg/fancy.py": "def go():\n    return 1\n", "pkg/needed.py": "def go():\n    return 1\n", "pkg/typing_only.py": "T = int\n",
            "pkg/first.py": "from .second import two\n\n\ndef one():\n    return two()\n",
            "pkg/second.py": "def two():\n    return 2\n\n\ndef back():\n    from .first import one\n    return one\n"})
        removed = ["heads", "fancy", "needed", "typing_only"]
        capabilities = [{"id": "core", "label": "Core", "required": True, "paths": ["pkg/__init__.py", "pkg/registry.py", "pkg/core.py"]},
                        {"id": "first", "label": "First", "paths": ["pkg/first.py"]}, {"id": "second", "label": "Second", "paths": ["pkg/second.py"]},
                        *({"id": name, "label": name, "paths": ["pkg/%s.py" % name]} for name in removed)]
        plan = self.planned(root, capabilities, removed)
        # The index has what the module calls when it is imported, and the call through the guarded import.
        index = self.index(root, {"register": ("pkg/registry.py", 1), "go_fancy": ("pkg/fancy.py", 1)}, [
            ("pkg/heads.py", "register", "calls", "import", 4), ("pkg/core.py", "go_fancy", "calls", "import", 12)])
        report = scope_check.check_scope(root, plan, index)
        record = root.parent / "scope-check.json"
        record.write_text(json.dumps({"mode": "report", "report": report}), encoding="utf-8")
        told = structure_details.scope_findings(record, plan)["classes"]
        uses = told["kept_uses_removed"]
        self.assertEqual([(entry["target"], entry.get("guarded", False), [(place["line"], place["kind"], place.get("guarded")) for place in entry["places"]])
                          for entry in uses["entries"]], [
            ("pkg/needed.py", False, [(8, "imports", None)]),
            ("pkg/fancy.py", True, [(3, "imports", "import_error"), (12, "calls", "import_error")]),
            ("pkg/typing_only.py", True, [(7, "imports", "type_checking")])])
        # What the list counts is what the check counts: the pairs that can refuse, and the guarded ones apart.
        counts = report["counts"]["kept_uses_removed"]
        self.assertEqual((uses["count"] - uses["guarded"], uses["guarded"]), (counts["pairs"], counts["guarded_pairs"]))
        self.assertEqual((counts["pairs"], counts["guarded_pairs"]), (1, 2))
        self.assertEqual([(entry["source"], entry["target"], entry["form"]) for entry in told["runs_at_import"]["entries"]],
                         [("pkg/__init__.py", "pkg/heads.py", "names")])
        self.assertEqual([(entry["source_capabilities"], entry["target_capabilities"], entry.get("init_only", False), entry.get("mutual", False))
                          for entry in told["undeclared_dependencies"]["entries"]],
                         [(["core"], ["first"], True, False), (["first"], ["second"], False, True), (["second"], ["first"], False, True)])
        # A page that may be shared, and the run page: the count of the guarded pairs, and no other word of a mark.
        for name, shown in (("the plan's view", _public_scope_check({**report, "mode": "report"})), ("the run page", run_dashboard._scope_record(record))):
            with self.subTest(name):
                self.assertEqual(shown["classes"]["kept_uses_removed"], {"pairs": 1, "guarded_pairs": 2, "sites": 1})
                for mark in ("import_error", "type_checking", "init_only", "mutual", '"form"', '"guarded"', "pkg/", "names"):
                    self.assertNotIn(mark, json.dumps(shown), mark)


class ScopeRouteTests(StructureRouteTests):
    """The same route carries the findings of the review's scope check, to the same page and to nobody else."""

    # The tests of the route itself are StructureRouteTests'; here are the ones of what it adds.
    test_the_reviews_own_page_is_told_the_places_the_hints_and_the_unindexed_files = None
    test_a_review_without_a_report_says_so_and_looks_again_when_asked_again = None
    test_a_public_reviews_gateway_never_carries_a_place_a_symbol_or_a_hint = None

    def setUp(self):
        super().setUp()
        from nanolize import scope_check
        self.record = self.base / "scope-check.json"
        self.record.write_text(json.dumps({"mode": "block", "report": scope_report()}), encoding="utf-8")
        # The page of such a review: the public view of the plan with the check beside it, in classes and counts.
        output = self.base / "scope-review.html"
        write_capability_view(_public_plan({**self.controller.plan, "scope_check": {"mode": "block", **scope_check.public(scope_report())}}),
                              output, execution={"mode": "api", "submit_url": "/api/jobs",
                                                 "operation_contract_digest": self.controller.operation_contract_digest})
        self.document = output.read_bytes()
        self.checked = ReviewServer(self.controller, auth_token=self.secret, document=self.document, store=self.store,
                                    scope_record=self.record)
        self.serve(self.checked)
        self.cookie = self.get(self.checked, "/?key=" + self.checked.page_key)[2]["Set-Cookie"].split(";", 1)[0]
        self.private = self.checked  # what the inherited test of who is answered asks

    def test_the_reviews_own_page_is_told_the_findings_beside_the_places(self):
        # Before: the route answered with the places of the binding report alone, and a review whose manifest
        # was bound to nothing told its page nothing at all.
        with patch.object(structure_details, "scope_findings", wraps=structure_details.scope_findings) as read:
            answer = json.loads(self.get(self.checked, STRUCTURE_ROUTE, Cookie=self.cookie)[1])
            self.assertEqual(answer, {**EXPECTED, "scope_check": FINDINGS})
            # Asked again: the same answer, and the record is read once (it is written before the service starts).
            self.assertEqual(json.loads(self.get(self.checked, STRUCTURE_ROUTE, Cookie=self.cookie)[1]), answer)
            self.assertEqual(read.call_count, 1)
        # A review without a binding report has its findings all the same: a check needs no bound manifest.
        bare = ReviewServer(self.controller, auth_token=self.secret, document=self.document, store=self.base / "no-store",
                            scope_record=self.record)
        self.serve(bare)
        cookie = self.get(bare, "/?key=" + bare.page_key)[2]["Set-Cookie"].split(";", 1)[0]
        for _ in range(2):  # an answer without places is looked for again; the findings stay beside it
            self.assertEqual(json.loads(self.get(bare, STRUCTURE_ROUTE, Cookie=cookie)[1]),
                             {"schema_version": 1, "available": False, "reason": "no_store", "scope_check": FINDINGS})
        # A review that made no check, and one whose record cannot be read, answer as they did.
        for name, record in (("no record", self.base / "absent.json"), ("a check that could not be made", self.base / "failed.json")):
            (self.base / "failed.json").write_text(json.dumps({"mode": "block", "report": {
                "schema_version": 1, "operation": "scope_check", "status": "unavailable", "reason": "ValueError"}}))
            with self.subTest(name):
                plain = ReviewServer(self.controller, auth_token=self.secret, document=self.document, store=self.store, scope_record=record)
                self.serve(plain)
                cookie = self.get(plain, "/?key=" + plain.page_key)[2]["Set-Cookie"].split(";", 1)[0]
                self.assertEqual(json.loads(self.get(plain, STRUCTURE_ROUTE, Cookie=cookie)[1]), EXPECTED)

    def test_the_marks_of_a_finding_reach_the_owners_page_and_no_visitor(self):
        from nanolize import scope_check
        marked = marked_report()
        record = self.base / "marked-scope-check.json"
        record.write_text(json.dumps({"mode": "block", "report": marked}), encoding="utf-8")
        output = self.base / "marked-review.html"
        write_capability_view(_public_plan({**self.controller.plan, "scope_check": {"mode": "block", **scope_check.public(marked)}}),
                              output, execution={"mode": "api", "submit_url": "/api/jobs",
                                                 "operation_contract_digest": self.controller.operation_contract_digest})
        document = output.read_bytes()
        review = ReviewServer(self.controller, auth_token=self.secret, document=document, store=self.store, scope_record=record)
        self.serve(review)
        cookie = self.get(review, "/?key=" + review.page_key)[2]["Set-Cookie"].split(";", 1)[0]
        # The owner's page is told which findings are guarded and how, the form of the import, and the two marks of a pair.
        told = json.loads(self.get(review, STRUCTURE_ROUTE, Cookie=cookie)[1])["scope_check"]["classes"]
        self.assertEqual([(entry["target"], entry.get("guarded")) for entry in told["kept_uses_removed"]["entries"]],
                         [("b_needed.py", None), ("a_fancy.py", True), ("c_types.py", True)])
        for mark in MARKS:
            self.assertIn(mark, json.dumps(told), mark)
        # A visitor's page has the count of the guarded pairs and no other word of them; the route is not the gateway's.
        gateway = public_review.PublicReviewServer(review.url, self.secret, document,
            origin="https://review.example.test", manifest_sha256=self.controller.plan["manifest_sha256"],
            operation_contract_digest=self.controller.operation_contract_digest, state_path=self.base / "marked-public-jobs.json")
        self.serve(gateway)
        public = {"Host": "review.example.test"}
        code, page, headers = self.get(gateway, "/", **public)
        self.assertEqual((code, page), (200, document))
        data = page.split(b'<script id="nanolize-data" type="application/json">', 1)[1].split(b"</script>", 1)[0].decode()
        self.assertEqual(json.loads(data)["plan"]["scope_check"]["classes"]["kept_uses_removed"], {"pairs": 1, "guarded_pairs": 2, "sites": 2})
        self.assertEqual(json.loads(data)["plan"]["scope_check"]["blocking"], ["kept_uses_removed", "bind_missing"])
        for mark in MARKS:
            self.assertNotIn(mark, data, mark)
        with patch.object(ReviewServer, "structure", side_effect=AssertionError("the private service was asked")):
            for sent in ({}, {"Cookie": headers["Set-Cookie"].split(";", 1)[0]}, {"Cookie": cookie}):
                self.assertEqual(self.get(gateway, STRUCTURE_ROUTE, **public, **sent)[0], 404)

    def test_the_pages_note_of_the_check_counts_the_guarded_pairs_as_its_section_does(self):
        # Before: the note among the page's planning notes said "0 kept-to-removed references" (the check's
        # summary counts the pairs a submission can be held back for) beside a section that said "In 2 pairs".
        from nanolize import execution_server, scope_check
        note = lambda report: execution_server._review_plan(
            self.controller, 0, scope_check.summary(report), {"mode": "block", **scope_check.public(report)})["limitations"]
        guard = ("every use goes through an import the kept code is written to do without (under TYPE_CHECKING, or in a "
                 "try that catches the failed import), and no submission is held back for ")
        after = " The receipt of this review names the findings to its owner; a submission makes the check again for the selection it sends."
        marked = marked_report()
        [said] = [line for line in note(marked) if line.startswith("Scope check of this selection")]
        self.assertIn(": 1 kept-to-removed reference; ", said)
        self.assertTrue(said.endswith(" named by kept code or tests). 2 more kept-to-removed references are counted apart from those above: "
                                      + guard + "them." + after), said)
        marked["counts"]["kept_uses_removed"] = {"pairs": 0, "guarded_pairs": 1, "sites": 0}
        [said] = [line for line in note(marked) if line.startswith("Scope check of this selection")]
        self.assertIn(": 0 kept-to-removed references; ", said)
        self.assertTrue(said.endswith(". 1 more kept-to-removed reference is counted apart from those above: " + guard + "it." + after), said)
        # No guarded pair, a record older than the count, and a count that is no whole number: the note as it was.
        plain = scope_report()
        [said] = [line for line in note(plain) if line.startswith("Scope check of this selection")]
        self.assertEqual(said, scope_check.summary(plain) + after)
        for odd in (None, {}, {"classes": []}, {"classes": {"kept_uses_removed": 3}}, *(
                {"classes": {"kept_uses_removed": {"pairs": 1, "guarded_pairs": value, "sites": 1}}}
                for value in (0, -1, True, "2", 1.5, None, [2], STATE))):
            self.assertEqual(execution_server._guarded_note(odd), "", odd)
        # A number and fixed words: nothing a finding names.
        for word in ("a_fancy.py", "c_types.py", "import_error", "type_checking", SCOPE_SYMBOL):
            self.assertNotIn(word, json.dumps(note(marked_report())), word)

    def test_a_visitor_is_given_the_classes_and_counts_and_no_finding(self):
        gateway = public_review.PublicReviewServer(self.checked.url, self.secret, self.document,
            origin="https://review.example.test", manifest_sha256=self.controller.plan["manifest_sha256"],
            operation_contract_digest=self.controller.operation_contract_digest, state_path=self.base / "scope-public-jobs.json")
        self.serve(gateway)
        public = {"Host": "review.example.test"}
        code, page, headers = self.get(gateway, "/", **public)
        self.assertEqual((code, page), (200, self.document))
        session = headers["Set-Cookie"].split(";", 1)[0]
        with patch.object(ReviewServer, "structure", side_effect=AssertionError("the private service was asked")):
            for headers in ({}, {"Cookie": session}, {"Cookie": self.cookie}, {"Authorization": "Bearer " + self.secret}):
                with self.subTest(headers=sorted(headers)):
                    code, raw, _ = self.get(gateway, STRUCTURE_ROUTE, **public, **headers)
                    self.assertEqual((code, json.loads(raw)), (404, {"error": "Route not found"}))
        # The page a visitor is served has the check in classes and counts...
        data = json.loads(page.split(b'<script id="nanolize-data" type="application/json">', 1)[1].split(b"</script>", 1)[0])
        shown = data["plan"]["scope_check"]
        self.assertEqual((shown["mode"], shown["index"], shown["blocking"]), ("block", "read", ["kept_uses_removed", "bind_missing"]))
        self.assertEqual(shown["classes"]["kept_uses_removed"], {"pairs": 1, "guarded_pairs": 0, "sites": 3})
        self.assertEqual(sorted(shown), ["blocking", "classes", "index", "mode", "operation", "schema_version", "status", "without_index"])
        # ...and nothing a finding names: no symbol, no words of a remedy, no file that only a finding has, and
        # under the check no key but the classes' and their counts'.
        for secret in (SCOPE_SYMBOL, HINTED, REMEDY, STATE, "hidden_helper", "REGISTRY.register", "configs/base.yaml", "pkg/__init__.py"):
            self.assertNotIn(secret.encode(), page, secret)
        self.assertEqual({key for held in shown["classes"].values() for key in held},
                         {"pairs", "guarded_pairs", "sites", "imports", "with_registrations", "calls", "capabilities", "symbols", "pairs_without_fact",
                          "files", "named", "named_by_name", "status", "main", "draft", "holds"})
        self.assertTrue(all(type(value) in (int, bool, str) for held in shown["classes"].values() for value in held.values()))


class StartedReviewScopeCheckTests(scoped.Fixture):
    """A review as it is really started: what its page holds of the check it made, and what its service adds."""

    def start(self, **options):
        receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed", unattended=True, **options)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        page = (self.state / "reviews" / receipt["review_id"] / "review.html").read_bytes()
        data = json.loads(page.split(b'<script id="nanolize-data" type="application/json">', 1)[1].split(b"</script>", 1)[0])
        return receipt, page, data

    def told(self, receipt):
        """What the review's service tells its own page: the page is opened with its key, then asks."""
        address, key = receipt["url"].split("/?key=")
        connection = http.client.HTTPConnection("127.0.0.1", int(address.rsplit(":", 1)[1]), timeout=30)
        self.addCleanup(connection.close)
        connection.request("GET", "/?key=" + key)
        response = connection.getresponse()
        response.read()
        connection.request("GET", STRUCTURE_ROUTE, headers={"Cookie": response.headers["Set-Cookie"].split(";", 1)[0]})
        response = connection.getresponse()
        return response.status, json.loads(response.read())

    def test_the_page_has_the_check_in_classes_and_counts_and_the_owners_page_is_told_the_findings(self):
        receipt, page, data = self.start(scope_check="block")
        shown = data["plan"]["scope_check"]
        self.assertEqual({key: shown[key] for key in ("mode", "status", "index", "blocking")},
                         {"mode": "block", "status": "checked", "index": "none", "blocking": ["kept_uses_removed"]})
        self.assertEqual(shown["without_index"], {"missing": ["runs_at_import", "interface_gaps", "hints"],
                                                  "reduced": ["kept_uses_removed", "init_imports_removed_module", "init_reexports_removed",
                                                              "undeclared_dependencies"]})
        self.assertEqual(shown["classes"]["kept_uses_removed"], {"pairs": 1, "guarded_pairs": 0, "sites": 1})
        # The review is one job: its readiness class holds the main job's audit and says nothing of a draft job.
        self.assertEqual(shown["classes"]["readiness"], {"status": "run", "main": "ready"})
        # The statement the finding quotes is in the review's own record and on no page.
        self.assertNotIn(b"import optional", page)
        self.assertIn("extra import optional", (self.state / "reviews" / receipt["review_id"] / "scope-check.json").read_text())
        # The fixture's manifest is bound to no index: no places, and the findings all the same.
        code, answer = self.told(receipt)
        self.assertEqual((code, answer["available"], answer["scope_check"]["mode"], answer["scope_check"]["index"]), (200, False, "block", "none"))
        self.assertEqual(answer["scope_check"]["classes"]["kept_uses_removed"], {"count": 1, "guarded": 0, "entries": [{
            "source": "core.py", "target": "extra.py", "source_capabilities": ["core"], "target_capabilities": ["extra"], "total": 1,
            "places": [{"line": 2, "kind": "imports", "name": "extra import optional"}]}]})

    def test_a_review_that_made_no_check_has_none_on_its_page_or_in_its_answer(self):
        receipt, _, data = self.start()
        self.assertNotIn("scope_check", data["plan"])
        code, answer = self.told(receipt)
        self.assertEqual((code, "scope_check" in answer, answer["available"]), (200, False, False))


if __name__ == "__main__":
    unittest.main()
