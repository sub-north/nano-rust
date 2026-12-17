# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Post-run graph reports share CLI/MCP inputs and preserve finite verification outcomes."""
import io
import hashlib
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nanolize.cli import main
from nanolize import execution, rewrite
import test_rewrite_execution as rewrite_fixture


class ReportAdapterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-report-adapters-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def invoke(self, arguments):
        stream = io.StringIO()
        with redirect_stdout(stream):
            code = main(arguments + ["--json"])
        return code, json.loads(stream.getvalue())

    def test_cli_and_mcp_report_accept_site_and_explicit_mapping(self):
        from nanolize import mcp_server
        mapping = {"schema_version": 1, "capabilities": {"core": ["new.py"]}}
        path = self.root / "mapping.json"
        path.write_text(json.dumps(mapping))
        with patch("nanolize.workflow.create_run_report", return_value={"status": "checks_passed", "budget_status": "met"}) as operation:
            code, _ = self.invoke(["report", "candidate", "--verification", "verified.json",
                "--site", "report-site", "--mapping", str(path)])
            self.assertEqual(code, 0)
            self.assertEqual(operation.call_args.kwargs["site_output"], "report-site")
            self.assertEqual(operation.call_args.kwargs["mapping"], str(path))
            mcp_server.create_run_report("candidate", "verified.json", site_output="mcp-site", mapping=mapping)
            self.assertEqual(operation.call_args.kwargs["site_output"], "mcp-site")
            self.assertEqual(operation.call_args.kwargs["mapping"], mapping)

    def test_review_public_destination_is_explicit_and_forwarded_by_both_adapters(self):
        from nanolize import mcp_server
        caps = self.root / "capabilities.json"
        caps.write_text(json.dumps({"schema_version": 1, "capabilities": []}))
        with patch("nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as start:
            code, _ = self.invoke(["review", "candidate", "--capabilities", str(caps),
                "--state-root", str(self.root / "state"), "--allow-execution",
                "--report-repository", "owner/reports", "--report-branch", "reports"])
            self.assertEqual(code, 0)
            self.assertEqual(start.call_args.kwargs["report_repository"], "owner/reports")
            self.assertEqual(start.call_args.kwargs["report_branch"], "reports")
            mcp_server.start_execution_review("candidate", {}, "state", report_repository="owner/reports", report_branch="reports", allow_execution=True)
            self.assertEqual(start.call_args.kwargs["report_repository"], "owner/reports")
            self.assertEqual(start.call_args.kwargs["report_branch"], "reports")

    def test_publish_and_status_adapters_preserve_permission_and_pending_state(self):
        from nanolize import mcp_server
        pending = {"status": "pending", "expected_url": "https://reports.example/report/"}
        with patch("nanolize.report_publication.publish_report_site", return_value=pending) as publish:
            code, result = self.invoke(["report-publish", "site", "--repository", "owner/reports"])
            self.assertEqual(code, 0)
            self.assertFalse(publish.call_args.kwargs["allow_publication"])
            self.assertNotIn("url", result)
            self.invoke(["report-publish", "site", "--repository", "owner/reports", "--allow-publication", "--prefix", "reports/run"])
            self.assertTrue(publish.call_args.kwargs["allow_publication"])
            self.assertEqual(publish.call_args.kwargs["prefix"], "reports/run")
            mcp_server.publish_report_site("site", "owner/reports")
            self.assertFalse(publish.call_args.kwargs["allow_publication"])
        with patch("nanolize.report_publication._run", side_effect=AssertionError("Unauthorized publication reached subprocess")):
            code, result = self.invoke(["report-publish", "missing", "--repository", "owner/reports"])
            self.assertEqual(code, 2)
            self.assertEqual(result["error"], "PermissionError")
        receipt = self.root / "receipt.json"
        receipt.write_text(json.dumps(pending))
        with patch("nanolize.report_publication.report_publication_status", return_value={"status": "failed"}) as refresh:
            code, result = self.invoke(["report-status", str(receipt)])
            self.assertEqual(code, 1)
            self.assertEqual(result["status"], "failed")
            refresh.assert_called_once_with(pending)
            mcp_server.report_publication_status(pending)
            self.assertEqual(refresh.call_count, 2)


class ReportPipelineTests(unittest.TestCase):
    # Reuse only fixture helpers; avoid inheriting its unrelated regression tests.
    git = rewrite_fixture.RewriteExecutionTests.git
    wait = rewrite_fixture.RewriteExecutionTests.wait
    private = rewrite_fixture.RewriteExecutionTests.private
    assert_original_unchanged = rewrite_fixture.RewriteExecutionTests.assert_original_unchanged
    write_runner = rewrite_fixture.RewriteExecutionTests.write_runner
    controller = rewrite_fixture.RewriteExecutionTests.controller
    selection = rewrite_fixture.RewriteExecutionTests.selection
    run_job = rewrite_fixture.RewriteExecutionTests.run_job

    def setUp(self):
        rewrite_fixture.RewriteExecutionTests.setUp(self)
        mapping = {"schema_version": 1, "capabilities": {"core": ["core.py"], "extra": ["extra.py"]}}
        with self.runner.open("a") as script:
            script.write("(root/" + repr(rewrite.REPORT_MAPPING) + ").write_text(" + repr(json.dumps(mapping)) + ")\n")

    def test_real_rewrite_generates_report_with_gaps_and_isolates_mapping_and_publication(self):
        controller, job = self.run_job()
        self.assertEqual(job["status"], "completed_with_gaps", job)
        self.assertEqual(job["result"]["installation"]["status"], "not_configured")
        public = job["result"]["report_site"]
        self.assertEqual(public["status"], "generated", public)
        self.assertEqual(public["publication_status"], "not_requested")
        self.assertNotIn("site_dir", public)
        receipt = json.loads(self.private(job, "report-site.json").read_text())
        site = Path(receipt["site_dir"])
        data = json.loads((site / "data.json").read_text())
        by_id = {node["id"]: node for node in data["nodes"]}
        self.assertEqual(by_id["core"]["loc"]["after"], 2)
        self.assertEqual(by_id["extra"]["loc"]["after"], 2)
        self.assertEqual(data["installation"]["status"], "not_run")
        self.assertTrue((site / "index.html").is_file())
        self.assertNotIn(rewrite.REPORT_MAPPING, self.git("ls-tree", "--name-only", job["branch"]))
        self.assertFalse(self.private(job, "worktree").joinpath(rewrite.REPORT_MAPPING).exists())
        self.assertTrue(self.private(job, "report-mapping.json").is_file())
        self.assert_original_unchanged()
        # Host failure is isolated from candidate verification and keeps local artifacts.
        config = json.loads(self.private(job, "config.json").read_text())
        verified = json.loads(self.private(job, "verification.json").read_text())
        with patch("nanolize.report_publication.publish_report_site", side_effect=RuntimeError("Hosting unavailable")), patch("nanolize.execution._event"):
            failed = execution._deliver_report_site({**config, "report_repository": "owner/reports"}, verified, {"status": "not_configured"})
        self.assertEqual(failed["status"], "generated")
        self.assertEqual(failed["publication_status"], "failed")
        self.assertTrue((site / "index.html").is_file())
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps")
        # Ordinary immutable reuse succeeds; an elapsed run deadline prevents hosting.
        cached = execution._deliver_report_site(config, verified, {"status": "not_configured"})
        self.assertEqual(cached["status"], "generated")
        with patch("nanolize.execution._guard", side_effect=execution.JobBudgetExceeded("Deadline elapsed")), patch("nanolize.report_publication.publish_report_site") as publish:
            expired = execution._deliver_report_site({**config, "report_repository": "owner/reports"}, verified, {"status": "not_configured"})
            self.assertEqual(expired["status"], "generated")
            self.assertEqual(expired["publication_status"], "not_attempted")
            publish.assert_not_called()
        # Updating both a public asset and its manifest cannot counterfeit the saved receipt.
        data["summary"]["after"] += 1
        (site / "data.json").write_text(json.dumps(data))
        manifest_path = site / "nanolize-report-site.json"
        manifest = json.loads(manifest_path.read_text())
        for row in manifest["files"]:
            if row["path"] == "data.json":
                row["sha256"] = hashlib.sha256((site / "data.json").read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
        from nanolize.report_publication import _snapshot
        _snapshot(site)  # The public file inventory is internally consistent.
        with patch("nanolize.report_publication.publish_report_site") as publish:
            tampered = execution._deliver_report_site({**config, "report_repository": "owner/reports"}, verified, {"status": "not_configured"})
            self.assertEqual(tampered["status"], "failed")
            publish.assert_not_called()
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps")

    TOOL = ".devcontainer/devcontainer.json"  # a file other tools obey: no candidate holds an author's (rewrite.acted_on)

    def map_files(self, core):
        """The author also writes a container definition, and maps ``core`` to the core capability."""
        mapping = {"schema_version": 1, "capabilities": {"core": core, "extra": ["extra.py"]}}
        with self.runner.open("a") as script:
            script.write("(root/'.devcontainer').mkdir(exist_ok=True)\n(root/" + repr(self.TOOL) + ").write_text('{}')\n"
                         "(root/" + repr(rewrite.REPORT_MAPPING) + ").write_text(" + repr(json.dumps(mapping)) + ")\n")

    def test_a_mapped_file_that_integration_left_out_of_the_candidate_does_not_void_the_report(self):
        # Before: the author's mapping was saved as it was written. A file the author wrote and mapped,
        # and integration left out of the candidate, was then a file the candidate does not have, and
        # the delivery had no report: "Report mappings must name candidate repository-relative source files".
        self.map_files(["core.py", self.TOOL])
        controller, job = self.run_job()
        self.assertEqual(job["status"], "completed_with_gaps", job)
        self.assertFalse(self.private(job, "worktree").joinpath(self.TOOL).exists())
        self.assertTrue(self.private(job, "authoring").joinpath(self.TOOL).is_file())
        error = self.private(job, "report-site-error.json")
        self.assertEqual(job["result"]["report_site"]["status"], "generated", error.read_text() if error.exists() else "")
        # The saved mapping names the candidate's files, and the record says what was taken out of it.
        expected = {"mapping": {"schema_version": 1, "capabilities": {"core": ["core.py"], "extra": ["extra.py"]}},
                    "left_out": [self.TOOL]}
        self.assertEqual(json.loads(self.private(job, "report-mapping.json").read_text()), expected)
        self.assertEqual(json.loads(self.private(job, "attempts/1/report-mapping.json").read_text()), expected)
        data = json.loads((Path(json.loads(self.private(job, "report-site.json").read_text())["site_dir"]) / "data.json").read_text())
        self.assertEqual({node["id"]: node["loc"]["after"] for node in data["nodes"] if node["id"] in {"core", "extra"}},
                         {"core": 2, "extra": 2})
        self.assert_original_unchanged()

    def test_a_mapped_path_that_no_draft_holds_still_voids_the_report(self):
        # What an author made up is no file integration left out: it stays in the mapping and is refused.
        self.map_files(["core.py", "invented.py"])
        controller, job = self.run_job()
        self.assertEqual(job["status"], "completed_with_gaps", job)
        self.assertEqual(json.loads(self.private(job, "report-mapping.json").read_text()), {
            "mapping": {"schema_version": 1, "capabilities": {"core": ["core.py", "invented.py"], "extra": ["extra.py"]}}})
        self.assertEqual(job["result"]["report_site"]["status"], "failed")
        self.assertIn("Report mappings must name candidate repository-relative source files",
                      self.private(job, "report-site-error.json").read_text())

    def test_only_a_file_of_the_drafts_that_the_candidate_lacks_is_taken_out_of_a_mapping(self):
        from nanolize.job_tools import authoring
        drafts, candidate = self.base / "drafts", self.base / "candidate"
        for directory, names in ((drafts, ["core.py", self.TOOL, "AGENTS.md", "settings.toml"]), (candidate, ["core.py", "settings.toml"])):
            for name in names:
                (directory / name).parent.mkdir(parents=True, exist_ok=True)
                (directory / name).write_text("x = 1\n")
        mapping = {"schema_version": 1, "check_targets": {"check": ["core"]}, "capabilities": {
            "core": ["core.py", self.TOOL, "invented.py", "../drafts/core.py", "settings.toml"], "extra": ["AGENTS.md", self.TOOL]}}
        taken, left_out = authoring.candidate_mapping(mapping, drafts, candidate)
        self.assertEqual(left_out, [self.TOOL, "AGENTS.md"])
        # Every other entry is as the author wrote it: what the candidate holds, what no draft holds, and
        # a path that leaves the drafts, which the report's reader refuses as before.
        self.assertEqual(taken, {**mapping, "capabilities": {
            "core": ["core.py", "invented.py", "../drafts/core.py", "settings.toml"], "extra": []}})
        self.assertEqual(mapping["capabilities"]["extra"], ["AGENTS.md", self.TOOL])  # the author's own is not changed
        # Nothing to take out, no mapping, or a file that is no mapping: as it is.
        plain = {"schema_version": 1, "capabilities": {"core": ["core.py"]}}
        for value in (plain, None, [], {"capabilities": ["core.py"]}, {"capabilities": {"core": "core.py", "extra": [3, None]}}):
            self.assertEqual(authoring.candidate_mapping(value, drafts, candidate), (value, []))

    def test_a_mapped_name_that_no_file_system_holds_is_no_file_of_the_drafts_and_stays_in_the_mapping(self):
        # Review: asking whether a file is there raises for a name too long for the file system
        # ("File name too long"). The error was taken for an unreadable mapping: the whole mapping was
        # dropped and the report made without one, where a path its author made up refuses the report.
        from nanolize.job_tools import authoring
        from nanolize.report_site import _mapping
        drafts, candidate = self.base / "drafts", self.base / "candidate"
        for directory, names in ((drafts, ["core.py", self.TOOL]), (candidate, ["core.py"])):
            for name in names:
                (directory / name).parent.mkdir(parents=True, exist_ok=True)
                (directory / name).write_text("x = 1\n")
        for long in ("pkg/" + "x" * 300 + ".py", "x" * 5000 + ".py", "/".join(["deep"] * 2000) + "/core.py"):
            mapping = {"schema_version": 1, "capabilities": {"core": ["core.py", long, self.TOOL]}}
            with self.subTest(length=len(long)):
                taken, left_out = authoring.candidate_mapping(mapping, drafts, candidate)
                # The file integration left out leaves the mapping as before; the name stays, as one no draft holds.
                self.assertEqual((taken, left_out), (
                    {"schema_version": 1, "capabilities": {"core": ["core.py", long]}}, [self.TOOL]))
                with self.assertRaises((ValueError, OSError)):  # and the report is refused for it
                    _mapping(taken, candidate, {"core"}, {"core.py"}, [])

    def test_pending_hosting_refresh_preserves_terminal_verification_and_hides_private_fields(self):
        directory = self.base / "pending-report"
        directory.mkdir()
        receipt = {"status": "pending", "repository": "owner/reports"}
        (directory / "report-publication.json").write_text(json.dumps(receipt))
        original = {"status": "completed_with_gaps", "result": {"verification_status": "unverified",
            "report_site": {"status": "generated", "publication_status": "pending"}}}
        # status() always reads a saved record; the refresh merges into it under its lock.
        execution._save(directory / "public.json", original)
        published = {"status": "published", "url": "https://reports.example/report/",
                     "site_dir": "/private/site", "token": "private-token"}
        with patch("nanolize.report_publication.report_publication_status", return_value=published) as refresh:
            result = execution._refresh_report_publication(directory, original)
            self.assertEqual(result["status"], "completed_with_gaps")
            self.assertEqual(result["result"]["verification_status"], "unverified")
            self.assertEqual(result["result"]["report_site"]["publication_status"], "published")
            self.assertNotIn("private", json.dumps(result))
            self.assertEqual(json.loads((directory / "public.json").read_text()), result)
            execution._refresh_report_publication(directory, result)
            refresh.assert_called_once_with(receipt)

    def test_refresh_never_recreates_a_missing_job_record(self):
        # Before: a test-only branch saved a fresh record, even in a deleted job directory.
        directory = self.base / "deleted-job"
        directory.mkdir()
        (directory / "report-publication.json").write_text(json.dumps({"status": "pending"}))
        record = {"status": "completed_with_gaps", "result": {"report_site": {"publication_status": "pending"}}}
        with patch("nanolize.report_publication.report_publication_status", return_value={"status": "published"}):
            with self.assertRaises(FileNotFoundError):
                execution._refresh_report_publication(directory, record)
        self.assertFalse((directory / "public.json").exists())
