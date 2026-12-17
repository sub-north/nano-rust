# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use a real local Git remote; never create a GitHub repository or upload data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from nanolize import report_publication as publication


class ReportPublicationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-report-publication-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.site = self.root / "site"
        self.site.mkdir()
        self.write_site()
        self.remote = self.root / "remote.git"
        self.git("init", "--bare", "-q", str(self.remote))
        self.repository_exists = True
        self.private = False
        self.pages = None
        self.build_status = "building"
        self.commands = []
        self.api_calls = []
        real_run = publication._run

        def run(argv, **kwargs):
            self.commands.append(list(argv))
            if argv[:3] == ["gh", "repo", "create"]:
                self.repository_exists = True
                return subprocess.CompletedProcess(argv, 0, "", "")
            if "remote" in argv and "add" in argv:
                argv = [*argv[:-1], str(self.remote)]
            return real_run(argv, **kwargs)

        self.run_patch = patch.object(publication, "_run", side_effect=run)
        self.run_patch.start()
        self.addCleanup(self.run_patch.stop)
        api_patch = patch.object(publication, "_api", side_effect=self.api)
        api_patch.start()
        self.addCleanup(api_patch.stop)
        verify_patch = patch.object(publication, "_verify_url", return_value=False)
        self.verify = verify_patch.start()
        self.addCleanup(verify_patch.stop)

    def git(self, *args, cwd=None):
        return subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@localhost", *args],
                              cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    def write_site(self, identity="rpt_example", extra=None):
        assets = {"index.html": b"<!doctype html><title>Public report</title>", "report.json": b'{"status":"partial"}'}
        assets.update(extra or {})
        for name, content in assets.items():
            target = self.site / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        self.manifest = {"schema_version": 1, "operation": "report_site", "public_safe": True,
                         "report_id": identity, "files": [{"path": name, "sha256": hashlib.sha256(value).hexdigest()}
                                                        for name, value in assets.items()]}
        self.save_manifest()

    def save_manifest(self):
        (self.site / publication.MANIFEST).write_text(json.dumps(self.manifest))

    def api(self, endpoint, *, method="GET", data=None, missing=False):
        self.api_calls.append((endpoint, method, data))
        base = "repos/example/reports"
        if endpoint == base:
            return {"private": self.private} if self.repository_exists else None
        if endpoint == base + "/pages":
            if method == "POST":
                self.pages = {**data, "public": True, "html_url": "https://reports.example/atlas/", "status": "built"}
            return self.pages
        if endpoint == base + "/pages/builds/latest":
            return {"status": self.build_status, "commit": self.git("--git-dir", str(self.remote), "rev-parse", "gh-pages")}
        raise AssertionError(endpoint)

    def publish(self, **kwargs):
        return publication.publish_report_site(self.site, "example/reports", allow_publication=True, **kwargs)

    def tree(self):
        return self.git("--git-dir", str(self.remote), "ls-tree", "-r", "--name-only", "gh-pages").splitlines()

    def test_authorization_and_validation_precede_network(self):
        with self.assertRaises(PermissionError):
            publication.publish_report_site(self.site, "example/reports")
        (self.site / "index.html").write_text("changed after generation")
        with self.assertRaisesRegex(ValueError, "changed after generation"):
            self.publish()
        self.assertFalse(self.api_calls)
        self.assertFalse(self.commands)

    def test_rejects_traversal_symlinks_and_unhashed_source(self):
        for name in ("../private.json", "/tmp/private.json", ".env", "source.py", "assets/.git/config"):
            with self.subTest(name=name):
                self.manifest["files"][0]["path"] = name
                self.save_manifest()
                with self.assertRaises(ValueError):
                    self.publish()
        self.write_site()
        (self.site / "index.html").unlink()
        (self.site / "index.html").symlink_to(self.site / "report.json")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.publish()
        self.assertFalse(self.api_calls)

    def test_private_repository_and_conflicting_pages_are_not_changed(self):
        self.private = True
        with self.assertRaisesRegex(ValueError, "public repository"):
            self.publish()
        self.assertFalse(self.commands)
        self.private = False
        self.pages = {"source": {"branch": "main", "path": "/docs"}}
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            self.publish()
        self.assertFalse(self.commands)
        self.assertTrue(all(method == "GET" for _, method, _ in self.api_calls))

    def test_new_public_repository_copies_only_manifest_assets_and_no_credentials(self):
        self.repository_exists = False
        (self.site / ".env").write_text("PRIVATE_TOKEN=do-not-publish")
        receipt = self.publish()
        self.assertEqual(receipt["status"], "pending")
        self.assertNotIn("url", receipt)
        self.assertEqual(receipt["expected_url"], "https://reports.example/atlas/reports/rpt_example/")
        self.assertEqual(self.tree(), [".nojekyll", "reports/rpt_example/index.html",
                                      "reports/rpt_example/nanolize-report-site.json", "reports/rpt_example/report.json"])
        self.assertIn(["gh", "repo", "create", "example/reports", "--public"], self.commands)
        self.assertNotIn("PRIVATE_TOKEN", json.dumps(receipt))
        self.assertFalse(any("--force" in argv for argv in self.commands))

    def test_existing_reports_survive_and_identical_retry_does_not_add_commit(self):
        first = self.publish()
        first_tree = self.tree()
        repeated = self.publish()
        self.assertEqual(first["commit"], repeated["commit"])
        self.write_site(identity="rpt_second", extra={"assets/chart.json": b"[1,2,3]"})
        second = self.publish()
        self.assertNotEqual(first["commit"], second["commit"])
        self.assertTrue(set(first_tree) <= set(self.tree()))
        self.assertIn("reports/rpt_second/assets/chart.json", self.tree())
        self.assertEqual(self.git("--git-dir", str(self.remote), "rev-list", "--count", "gh-pages"), "2")

    def test_prefix_collision_never_replaces_an_earlier_report(self):
        first = self.publish(prefix="reports/stable")
        self.write_site(extra={"report.json": b'{"status":"verified"}'})
        with self.assertRaisesRegex(ValueError, "different content"):
            self.publish(prefix="reports/stable")
        self.assertEqual(self.git("--git-dir", str(self.remote), "rev-parse", "gh-pages"), first["commit"])

    def test_failed_push_and_failed_build_never_return_a_public_url(self):
        original_git = publication._git

        def failed_push(directory, *args, **kwargs):
            if "push" in args:
                raise RuntimeError("Public report command failed: git")
            return original_git(directory, *args, **kwargs)

        with patch.object(publication, "_git", side_effect=failed_push), self.assertRaises(RuntimeError):
            self.publish()
        self.assertIsNone(self.pages)
        self.build_status = "errored"
        receipt = self.publish()
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["reason"], "github_pages_build_failed")
        self.assertNotIn("url", receipt)

    def test_a_site_github_reports_as_http_is_verified_over_https(self):
        # An account whose Pages use its own domain: a new project site is reported as http://, and answers over HTTPS.
        self.build_status = "built"
        real_api = self.api

        def api(endpoint, **options):
            answer = real_api(endpoint, **options)
            if endpoint.endswith("/pages") and answer:
                answer = {**answer, "html_url": "http://reports.example/atlas/", "https_enforced": False}
            return answer

        self.verify.return_value = True
        with patch.object(publication, "_api", side_effect=api):
            receipt = self.publish()
        self.assertEqual(receipt["status"], "published")
        self.assertEqual(receipt["url"], "https://reports.example/atlas/reports/rpt_example/")
        self.verify.assert_called_with(receipt["url"], receipt["index_sha256"])

    def test_a_pending_publication_says_what_it_waits_for(self):
        receipt = self.publish()  # pushed; the build has not finished
        self.assertEqual((receipt["status"], receipt["reason"]), ("pending", "github_pages_build_not_finished"))
        self.build_status = "built"
        receipt = publication.report_publication_status(receipt)  # built; the address does not serve it yet
        self.assertEqual((receipt["status"], receipt["reason"]), ("pending", "report_not_served_at_expected_url"))
        self.pages = {**self.pages, "public": False}
        self.assertEqual(publication.report_publication_status(receipt)["reason"], "github_pages_site_not_public")
        self.pages = {**self.pages, "public": True, "html_url": None}
        receipt = publication.report_publication_status(receipt)
        self.assertEqual((receipt["status"], receipt["reason"]), ("pending", "github_pages_address_unknown"))
        self.assertNotIn("expected_url", receipt)
        self.pages = {**self.pages, "html_url": "HTTP://reports.example/atlas/"}
        self.build_status = "errored"  # the newest build failed, and it is of another commit than this report's
        other = {"status": "errored", "commit": "0" * 40}
        real_api = self.api
        with patch.object(publication, "_api", side_effect=lambda endpoint, **options: (
                other if endpoint.endswith("/pages/builds/latest") else real_api(endpoint, **options))):
            receipt = publication.report_publication_status(receipt)
        self.assertEqual((receipt["status"], receipt["reason"], receipt["expected_url"]),
                         ("pending", "github_pages_latest_build_failed", "https://reports.example/atlas/reports/rpt_example/"))
        self.build_status = "built"
        self.pages = None
        self.assertEqual(publication.report_publication_status(receipt)["reason"], "github_pages_not_enabled")
        self.pages = {"source": {"branch": "gh-pages", "path": "/"}, "public": True, "html_url": "https://reports.example/atlas/"}
        self.verify.return_value = True
        receipt = publication.report_publication_status(receipt)
        self.assertEqual(receipt["status"], "published")
        self.assertNotIn("reason", receipt)

    def test_built_is_not_published_until_anonymous_content_matches(self):
        self.build_status = "built"
        receipt = self.publish()
        self.assertEqual(receipt["status"], "pending")
        self.verify.assert_called_once_with(receipt["expected_url"], receipt["index_sha256"])
        self.verify.return_value = True
        self.commands.clear()
        self.api_calls.clear()
        ready = publication.report_publication_status(receipt)
        self.assertEqual(ready["status"], "published")
        self.assertEqual(ready["url"], ready["expected_url"])
        self.assertTrue(ready["anonymous_access_verified"])
        self.assertFalse(self.commands)
        self.assertTrue(all(method == "GET" for _, method, _ in self.api_calls))

    def test_provider_errors_do_not_expose_private_stderr(self):
        failure = subprocess.CompletedProcess(["gh"], 1, "{}", "token=secret-private-output")
        with patch.object(publication, "_run", return_value=failure):
            with self.assertRaises(RuntimeError) as error:
                # Bypass the fixture's mocked API wrapper to exercise the real function.
                api = self.api_patch_original
                api("repos/example/reports")
        self.assertNotIn("secret", str(error.exception))


# Preserve the actual API wrapper for its credential-error regression test.
ReportPublicationTests.api_patch_original = staticmethod(publication._api)

if __name__ == "__main__":
    unittest.main()
