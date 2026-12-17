# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A bound manifest crosses the real planner, verifier, public view and Git worker."""

import copy
import json
import re
import subprocess
import unittest
from unittest.mock import patch

import test_execution as fixtures
import understanding_fixture as shapes
from nanolize import capability_verification as scoped
from nanolize import execution, pair
from nanolize.capabilities import plan_capabilities
from nanolize.leaf_test_design import _with_tests
from nanolize.public_view import render_public_preview
from nanolize.understanding import bind_understanding
from nanolize.viewer import write_capability_view


class UnderstandingIntegrationTests(unittest.TestCase):
    setUp = fixtures.ExecutionTests.setUp
    git = fixtures.ExecutionTests.git
    write_runner = fixtures.ExecutionTests.write_runner
    controller = fixtures.ExecutionTests.controller
    wait = fixtures.ExecutionTests.wait
    private = fixtures.ExecutionTests.private
    assert_original_unchanged = fixtures.ExecutionTests.assert_original_unchanged
    selection = fixtures.ExecutionTests.selection

    def index(self, name="index.db"):
        """A structure index of the fixture's project (core.py, extra.py and one test file): one call from
        the optional module into the core that the index resolved through an import, and one it guessed."""
        return shapes.written_index(self.base / name, self.root, self.original_head,
                                    {"read": ("core.py", 1), "export": ("extra.py", 1)},
                                    [("export", "read", "calls", "import", 2), ("export", "read", "references", "exact-match", 2),
                                     ("tests/test_core.py", "read", "imports", "import", 1)])

    def bound(self, manifest=None):
        result = bind_understanding(self.root, self.manifest if manifest is None else manifest, self.index())
        self.assertEqual(result["status"], "bound", result)
        self.assertEqual([(item["source"], item["target"], item["counts"]) for item in result["manifest"]["understanding"]["relations"]],
                         [("extra", "core", {"calls": 1})])
        self.assertEqual(list(result["report"]["hints"]), ["extra -> core"])
        return result["manifest"]

    def test_a_bound_manifest_without_checks_can_be_viewed_but_not_frozen_or_launched(self):
        # A bind leaves such a manifest unbound; one that lost its checks afterwards is held at the gate.
        self.manifest = self.bound()
        self.manifest["checks"] = []
        plan = plan_capabilities(self.root, self.manifest)
        write_capability_view(plan, self.base / "unchecked.html")
        with patch("nanolize.verification._run_check") as run_check:
            for start in (lambda: scoped.capture_capability_baseline(self.root, plan, allow_execution=True), self.controller):
                with self.assertRaisesRegex(ValueError, "needs explicit verification checks") as refused:
                    start()
                self.assertNotRegex(str(refused.exception), "Graphify|draft|mapping")
            run_check.assert_not_called()
        self.assertFalse(self.state.exists())
        # A block that says it is a draft is no block of this version: no plan carries it.
        self.manifest["understanding"]["review_status"] = "draft"
        with self.assertRaisesRegex(ValueError, "review"):
            plan_capabilities(self.root, self.manifest)

    def test_a_bound_manifest_runs_the_worker_and_verifies_frozen_source_after_edits(self):
        self.manifest = self.bound()
        fixtures.ExecutionTests.test_full_pipeline_commits_only_new_branch_and_keeps_evidence_private(self)

    def test_fresh_planning_rejects_changed_source_but_frozen_verifier_measures_it(self):
        self.manifest = self.bound()
        plan = plan_capabilities(self.root, self.manifest)
        baseline = scoped.capture_capability_baseline(self.root, plan, allow_execution=True)
        (self.root / "extra.py").unlink()
        (self.root / "core.py").write_text("def read(config, key, default):\n    return config.get(key) or default\n")
        with self.assertRaises(ValueError):
            plan_capabilities(self.root, self.manifest)
        self.git("add", "--all")
        self.git("commit", "-qm", "Regressed candidate")
        result = scoped.verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertEqual(result["status"], "regressed")
        self.assertEqual(result["tests"]["failed"], 1)

    def test_the_block_is_bound_to_the_selection_hash(self):
        self.manifest = self.bound()
        controller = self.controller()
        original = controller.plan["manifest_sha256"]
        self.assertEqual(controller.plan["understanding"], self.manifest["understanding"])
        changed = copy.deepcopy(self.manifest)
        changed["understanding"]["graph_sha256"] = "a" * 64
        changed_plan = plan_capabilities(self.root, changed)
        self.assertNotEqual(changed_plan["manifest_sha256"], original)
        selection = self.selection(controller)
        selection["manifest_sha256"] = changed_plan["manifest_sha256"]
        with self.assertRaisesRegex(ValueError, "manifest|review"):
            controller.submit(selection, "forged-graph")
        # A manifest with its knowledge is bound to the block by the knowledge too.
        from nanolize.knowledge import build_knowledge
        with_library = copy.deepcopy(self.manifest)
        with_library["knowledge"] = build_knowledge(plan_capabilities(self.root, self.manifest)["manifest"])
        plan_capabilities(self.root, with_library)
        with_library["understanding"]["graph_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "Knowledge source binding"):
            plan_capabilities(self.root, with_library)

    def test_a_job_plans_a_bound_manifest_on_its_worktree_on_a_draft_jobs_clone_and_after_its_test_design(self):
        # Every plan a job makes of a bound manifest checks the tree it is made on against its commit: the
        # job's worktree (a linked worktree), the second clone a draft job of a pair runs in, and the
        # worktree again once the test design has committed its tests.
        self.manifest = self.bound()
        controller = self.controller()
        plan = {key: value for key, value in controller.plan.items() if key != "operation_contract_digest"}
        config = {"selection": self.selection(controller), "size_target_policy": "advisory"}

        def planned(tree, manifest=None):
            result = execution._replan(config, tree, self.manifest if manifest is None else manifest)
            return {key: value for key, value in result.items() if key != "operation_contract_digest"}

        expected = planned(self.root)
        self.assertEqual({key: expected[key] for key in ("manifest_sha256", "understanding", "git_head")},
                         {key: plan[key] for key in ("manifest_sha256", "understanding", "git_head")})
        worktree = self.base / "job" / "worktree"
        worktree.parent.mkdir()
        self.git("worktree", "add", "--quiet", "-b", "nanolize/job", str(worktree), self.original_head)
        clone = pair.clone(self.root, self.original_head, self.state)
        for tree in (worktree, clone):
            with self.subTest(tree=tree.parent.name):
                self.assertEqual({**planned(tree), "root": plan["root"]}, {**expected, "root": plan["root"]})
        # The test design commits test files on the job's branch: the block's commit moves, nothing else.
        (worktree / "tests" / "test_nanolize_core.py").write_text("from core import read\n\n\ndef test_read():\n    assert read({}, 'x', 1) == 1\n")
        subprocess.run(["git", "add", "tests"], cwd=worktree, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm",
                        "Designed tests"], cwd=worktree, check=True, capture_output=True)
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=worktree, check=True, capture_output=True, text=True).stdout.strip()
        check = {"name": "designed-core", "argv": ["python", "-m", "pytest", "tests/test_nanolize_core.py"],
                 "capabilities": ["core"], "role": "contract", "test_nodes": ["tests/test_nanolize_core.py"]}
        designed = _with_tests(self.manifest, [{"check": check}], worktree)
        self.assertEqual(designed["understanding"]["source"], {**self.manifest["understanding"]["source"], "git_head": head})
        self.assertEqual({key: value for key, value in designed["understanding"].items() if key != "source"},
                         {key: value for key, value in self.manifest["understanding"].items() if key != "source"})
        after = planned(worktree, designed)
        self.assertEqual((after["git_head"], after["understanding"]["source"]["git_head"]), (head, head))
        self.assertEqual(after["selection"], expected["selection"])
        self.assertEqual([item["name"] for item in after["manifest"]["checks"]], ["core-contract", "designed-core"])
        # The manifest as it was bound still plans there: only test files were committed.
        planned(worktree)
        # A design that changed a file that is no test is refused, as before.
        (worktree / "core.py").write_text("def read(config, key, default):\n    return config.get(key, default)\n")
        with self.assertRaisesRegex(ValueError, "uncommitted"):
            _with_tests(self.manifest, [{"check": check}], worktree)
        subprocess.run(["git", "checkout", "-q", "core.py"], cwd=worktree, check=True, capture_output=True)
        # What is new with a block: a file that is no test and is not committed stops the plan of that tree
        # (a manifest without a block plans it), and a plan on a tree of other contents is stale.
        (clone / "notes.py").write_text("VALUE = 1\n")
        with self.assertRaisesRegex(ValueError, "uncommitted changes: notes.py"):
            planned(clone)
        planned(clone, {key: value for key, value in self.manifest.items() if key != "understanding"})

    def test_public_view_carries_the_block_without_its_private_parts(self):
        self.manifest = self.bound()
        plan = plan_capabilities(self.root, self.manifest)
        meta = plan["understanding"]
        secret = "private-graph-identity-do-not-publish"
        meta["source"]["files"][secret] = "f" * 64
        meta["diagnostics"].append({"code": "private", "message": secret})
        meta["sites"] = {"extra -> core": [{"path": secret, "line": 2}]}
        meta["behavior_verified"] = True
        output = self.base / "local.html"
        write_capability_view(plan, output)
        public = render_public_preview(output, "2030-01-02T03:04:05+00:00").decode()
        self.assertNotIn(secret, public)
        payload = json.loads(re.search(r'<script id="nanolize-data" type="application/json">(.*?)</script>',
                                       public, re.S).group(1))
        clean = payload["plan"]["understanding"]
        self.assertFalse(clean["behavior_verified"])
        self.assertEqual(clean["provider"], "codegraph")
        self.assertEqual(clean["relations"], self.manifest["understanding"]["relations"])
        self.assertEqual(clean["nodes"], self.manifest["understanding"]["nodes"])
        self.assertEqual(clean["coverage"], self.manifest["understanding"]["coverage"])
        self.assertNotIn("files", clean.get("source", {}))  # the file binding stays private, if a source is shown at all
        self.assertNotIn("sites", clean)
        self.assertNotIn("diagnostics", clean)
        self.assertEqual(payload["plan"]["manifest_sha256"], plan["manifest_sha256"])
        self.assertIn("NanolizeUnderstandingGraph", public)

    def test_malformed_public_graph_enums_fail_closed(self):
        self.manifest = self.bound()
        original = plan_capabilities(self.root, self.manifest)
        for index, mutate in enumerate((
            lambda m: m.update(review_status=[]),
            lambda m: m["nodes"][0].update(kind={}),
            lambda m: m["relations"][0].update(kind=[]),
            lambda m: m["relations"][0].update(evidence={}),
            lambda m: m["relations"][0].update(target="absent"),
        )):
            plan = copy.deepcopy(original)
            mutate(plan["understanding"])
            output = self.base / f"malformed-{index}.html"
            write_capability_view(plan, output)
            with self.subTest(index=index), self.assertRaises(ValueError):
                render_public_preview(output, "2030-01-02T03:04:05+00:00")

    def test_git_commit_handles_ignored_evidence_deletions_and_literal_names(self):
        # graphify-out: what an earlier version's run left in a repository stays skipped.
        (self.root / ".gitignore").write_text(".nanolize/\ngraphify-out/\n")
        self.git("add", ".gitignore")
        self.git("commit", "-qm", "Ignore private analysis")
        for dirname in (".nanolize", "graphify-out", "__pycache__", ".pytest_cache"):
            directory = self.root / dirname
            directory.mkdir()
            (directory / "private.json").write_text('{"secret": true}')
        (self.root / "extra.py").unlink()
        names = ("a [literal].txt", ":(exclude)literal.txt", "line\nbreak.txt", "-leading.txt")
        for name in names:
            (self.root / name).write_text("A public resource.\n")
        execution._commit(self.root)
        tracked = self.git("ls-tree", "-rz", "--name-only", "HEAD").split("\0")
        self.assertNotIn("extra.py", tracked)
        for name in names:
            self.assertIn(name, tracked)
        self.assertFalse(any("private.json" in name for name in tracked))

    def test_runner_cannot_commit_already_staged_private_graph(self):
        (self.root / "graphify-out").mkdir()
        (self.root / "graphify-out/graph.json").write_text('{"private": true}')
        self.git("add", "graphify-out")
        with self.assertRaisesRegex(ValueError, "Private analysis"):
            execution._commit(self.root)
        self.assertEqual(self.git("rev-parse", "HEAD"), self.original_head)
        self.assertTrue((self.root / "graphify-out/graph.json").is_file())


if __name__ == "__main__":
    unittest.main()
