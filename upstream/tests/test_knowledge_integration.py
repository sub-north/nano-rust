# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private knowledge survives real rewrite jobs without entering human views."""

import copy
import json
import unittest

import test_rewrite_execution as fixture
from nanolize import execution, rewrite
from nanolize.capabilities import plan_capabilities
from nanolize.knowledge import build_knowledge, compile_knowledge, read_knowledge_package
from nanolize.public_view import render_public_preview
from nanolize.viewer import write_capability_view


class KnowledgeIntegrationTests(unittest.TestCase):
    git = fixture.RewriteExecutionTests.git
    wait = fixture.RewriteExecutionTests.wait
    private = fixture.RewriteExecutionTests.private
    assert_original_unchanged = fixture.RewriteExecutionTests.assert_original_unchanged
    write_runner = fixture.RewriteExecutionTests.write_runner
    controller = fixture.RewriteExecutionTests.controller
    selection = fixture.RewriteExecutionTests.selection
    run_job = fixture.RewriteExecutionTests.run_job

    def setUp(self):
        fixture.RewriteExecutionTests.setUp(self)
        self.enrichment = {
            "schema_version": 1,
            "contracts": [
                {"id": "private-core-contract", "capabilities": ["core"], "kind": "interface",
                 "status": "reviewed", "statement": "PRIVATE_KNOWLEDGE_SENTINEL: preserve explicit falsey values.",
                 "details": {"inputs": ["A mapping, a key, and a default value."],
                             "outputs": ["The mapped value when the key exists; otherwise the default."]},
                 "evidence_ids": []},
                {"id": "private-extra-contract", "capabilities": ["extra"], "kind": "behavior",
                 "status": "reviewed", "statement": "OPTIONAL_KNOWLEDGE_SENTINEL: produce the text representation.",
                 "evidence_ids": []},
            ],
        }
        self.manifest["knowledge"] = build_knowledge(self.manifest, self.enrichment)

    def test_private_contracts_are_delivered_to_real_authoring_workspace(self):
        self.runner.write_text(self.runner.read_text() + "\n".join([
            "directory=root/data['knowledge']['directory']",
            "assert (directory/'index.json').is_file()",
            "knowledge=(directory/'contracts.jsonl').read_text()",
            "assert 'PRIVATE_KNOWLEDGE_SENTINEL' in knowledge",
            "assert 'ORIGINAL_IMPLEMENTATION_SENTINEL' not in knowledge",
            "assert 'ORACLE_OUTPUT_SENTINEL' not in knowledge",
        ]) + "\n")
        controller, job = self.run_job()
        self.assertEqual(job["status"], "completed_with_gaps", job)
        package = read_knowledge_package(self.private(job, "authoring/.nanolize-rewrite/knowledge"))
        self.assertIn("private-core-contract", {c["id"] for c in package["contracts"]})
        self.assertFalse(package["behavior_verified"])
        boundary = json.loads(self.private(job, "rewrite-state.json").read_text())
        self.assertTrue(boundary["fresh_agent_context_required"])
        self.assertFalse(boundary["os_enforced_source_isolation"])
        self.assert_original_unchanged()

    def test_all_human_html_paths_exclude_private_knowledge_and_keep_scope_digest(self):
        plan = self.controller().plan
        original = copy.deepcopy(plan)
        html = self.state / "knowledge-view.html"
        html.parent.mkdir(parents=True, exist_ok=True)
        write_capability_view(plan, html)
        nested = self.state / "nested-knowledge-view.html"
        write_capability_view(plan, nested, verification={"plan": plan},
                              report={"schema_version": 1, "operation": "nanolize_report", "nested": {"plan": plan}})
        for content in [html.read_text(), nested.read_text(), render_public_preview(html, "2030-01-01T00:00:00Z").decode()]:
            self.assertNotIn("PRIVATE_KNOWLEDGE_SENTINEL", content)
            self.assertNotIn("private-core-contract", content)
            self.assertIn(plan["manifest_sha256"], content)
        self.assertEqual(plan, original)

    def test_selection_omits_optional_requirements_and_mixed_contracts_block_execution(self):
        plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        package = compile_knowledge(plan)
        self.assertIn("PRIVATE_KNOWLEDGE_SENTINEL", json.dumps(package))
        self.assertNotIn("OPTIONAL_KNOWLEDGE_SENTINEL", json.dumps(package))
        self.assertFalse(package["blocking_issues"])
        mixed = {"schema_version": 1, "contracts": [{"id": "cross-module-obligation",
                 "capabilities": ["core", "extra"], "kind": "behavior", "status": "reviewed",
                 "statement": "Both outputs use the same value normalization.", "evidence_ids": []}]}
        self.manifest["knowledge"] = build_knowledge(self.manifest, mixed)
        plan = plan_capabilities(self.root, self.manifest, excluded=["extra"])
        self.assertTrue(compile_knowledge(plan)["blocking_issues"])
        with self.assertRaisesRegex(ValueError, "scope adaptation"):
            rewrite.contract(plan)

    def test_mutating_or_adding_knowledge_files_fails_before_verification(self):
        for attack in ["(directory/'contracts.jsonl').write_text('changed')",
                       "(directory/'injected.json').write_text('{}')",
                       "(directory/'unexpected-directory').mkdir()"]:
            with self.subTest(attack=attack):
                self.write_runner()
                self.runner.write_text(self.runner.read_text()
                    + "directory=root/data['knowledge']['directory']\n" + attack + "\n")
                controller = self.controller()
                job = self.wait(controller, controller.submit(self.selection(controller), "knowledge-mutation"))
                self.assertEqual(job["status"], "failed", job)
                failure = self.private(job, "failure.json").read_text()
                self.assertRegex(failure, "frozen contract, knowledge or feedback|Frozen knowledge package")
                self.assertFalse(self.private(job, "verification.json").exists())
                self.assert_original_unchanged()

    def test_knowledge_edit_changes_manifest_digest_and_old_browser_selection_is_rejected(self):
        original = self.controller()
        selection = self.selection(original)
        self.manifest["knowledge"]["contracts"][0]["statement"] += " Additional reviewed detail."
        updated = self.controller()
        self.assertNotEqual(original.plan["manifest_sha256"], updated.plan["manifest_sha256"])
        with self.assertRaises(ValueError):
            updated.submit(selection, "stale-knowledge")

    def test_frozen_checkpoint_rejects_new_knowledge_even_when_source_drafts_may_change(self):
        self.write_runner(oversized=True)
        _, job = self.run_job()
        directory = self.private(job, "checkpoint.json")
        checkpoint = json.loads(directory.read_text())
        config = json.loads(self.private(job, "config.json").read_text())
        execution._checkpoint(config, "frozen", checkpoint["frozen_hashes"], 0)
        self.private(job, "authoring/.nanolize-rewrite/knowledge/injected.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "knowledge or feedback changed"):
            execution._validate_checkpoint(config)


if __name__ == "__main__":
    unittest.main()
