# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The route of a run's first stage, joined: every step with the next one's real input.

The structure index is built (the stand-in bundle of test_codegraph_tool, which writes the
recorded index of the sample project), found in the store by the scope check of the first
manifest, kept current over the commit the contract conversion asks for, bound, checked again,
shown, and held to at the start of a review and at Submit. Each step is the function a host
calls (the tool of the server), and each arrow is a place where two modules that were written
apart meet: the store (the tool's) and its two readers (the bind, the scope check), the bound
manifest and the planner, the plan and the page, the review and the check.

No test uses the network, the real tool or a model.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import test_codegraph_tool as tool_tests
import understanding_fixture as shapes
from nanolize import codegraph_tool, job_structure, mcp_server, scope_check, understanding
from nanolize.execution import ExecutionController
from nanolize.execution_server import start_execution_review, stop_execution_review
from nanolize.public_view import render_public_preview
from nanolize.viewer import write_capability_view

# A test file of the project that reaches a private name in one of its two tests: the conversion leaves
# its check out, writes the other test into a file of its own and asks for that file to be committed.
INTERNAL_TEST = '''from shapes import Circle
from shapes.plugins import _builtin


def test_a_circle_is_named():
    assert Circle(1).name == "circle"


def test_the_plugins_module_is_loaded():
    assert _builtin is not None
'''


class RouteTests(tool_tests.BuildCase):
    def setUp(self):
        super().setUp()
        (self.repository / "tests" / "test_internal.py").write_text(INTERNAL_TEST)
        self.git("add", "tests/test_internal.py")
        self.git("commit", "--quiet", "--message", "A test of an internal name")
        self.head = self.git("rev-parse", "HEAD")
        # As a host does it: the repository of the run is the input worktree, on a branch of nanolize's own
        # made from that commit, where the files a conversion recovers are written and committed.
        from nanolize import input_branch
        self.checkout = self.repository
        self.repository = Path(input_branch.open_input(self.checkout, self.state)["path"])
        self.notes = self.base / "notes"
        self.notes.mkdir()
        self.manifest = shapes.manifest()
        self.manifest["checks"] += [
            {"name": "internal", "capabilities": ["core"],
             "argv": [sys.executable, "-m", "pytest", "-q", "tests/test_internal.py"]},
            # What each kept leaf prints, so that a job of the default selection is ready to start.
            {"name": "base-shape", "capabilities": ["base"], "compare": "output",
             "argv": [sys.executable, "-B", "-c", "from shapes import Shape; print(Shape.__name__)"]},
            {"name": "core-names", "capabilities": ["core"], "compare": "output",
             "argv": [sys.executable, "-B", "-c", "import shapes; print(sorted(shapes.__all__))"]}]
        self.first = self.notes / "manifest.json"
        self.first.write_text(json.dumps(self.manifest))

    def plan(self, manifest_path, name):
        answer = mcp_server.plan_capabilities(str(self.repository), manifest_path=str(manifest_path),
                                              plan_output=str(self.notes / name), state_root=str(self.state))
        return answer, json.loads((self.notes / name).read_text()), json.loads(Path(answer["scope_check"]["path"]).read_text())

    def test_the_index_is_built_found_kept_over_the_conversions_commit_bound_and_held_to_at_review_and_submit(self):
        # 1. The index is built once, into the store of the run's state directory.
        built = mcp_server.build_code_index(str(self.repository), str(self.state), allow_execution=True)
        self.assertEqual((built["status"], built["reused"]), ("ready", False), built)
        tree = self.git("rev-parse", "HEAD^{tree}")
        self.assertEqual((self.entries(), built["db_path"]), ([tree], str(self.store / tree / "codegraph.db")))
        # The receipt's lists are what the host reads before it writes the manifest: the module that registers.
        self.assertEqual({item["file"] for item in built["registrations"]}, {"shapes/plugins/builtin.py"})

        # 2. The first manifest, planned as a draft with the state directory: the scope check finds the index
        # in the store by the files of the checkout, and says that the manifest could be bound and is not.
        answer, draft, check = self.plan(self.first, "plan-draft.json")
        self.assertEqual((answer["scope_check"]["index"], check["index"]), ("read", "read"))
        self.assertEqual(check["bind_missing"], {"holds": True, "state": "unbound"})
        self.assertEqual(check["without_index"], {"missing": [], "reduced": []})
        self.assertEqual(scope_check.located(self.repository, draft, state_root=self.state)[1], Path(built["db_path"]))
        # What the draft's default selection leaves out and still needs: found before anything is converted.
        self.assertEqual([(item["source"], item["target"]) for item in check["init_imports_removed_module"]],
                         [("shapes/__init__.py", "shapes/plugins/__init__.py")])
        self.assertEqual([(item["target"], item["registrations"]) for item in check["runs_at_import"]],
                         [("shapes/plugins/__init__.py", 2)])

        # 3. The conversion: the check of the internal test is left out, the test that uses the contract alone
        # is written beside it, and the commit the report asks for moves HEAD and the tree.
        converted = self.notes / "converted.json"
        report = mcp_server.propose_contract(str(self.repository), str(self.first), str(converted))
        written = report["recovered_files"]["commit"]
        self.assertEqual(len(written), 1, report["recovered_files"])
        self.assertTrue(Path(written[0]).name.startswith("test_nanolize_recovered_"), written)
        subprocess.run(report["recovered_files"]["command"], shell=True, cwd=self.repository, check=True, capture_output=True)
        self.assertNotEqual(self.git("rev-parse", "HEAD"), self.head)
        self.assertNotEqual(self.git("rev-parse", "HEAD^{tree}"), tree)
        self.assertEqual(self.git("status", "--porcelain"), "")
        # That commit is on the input branch. The user's checkout is at the commit it was at, with nothing written.
        self.assertEqual((self.git("rev-parse", "HEAD", cwd=self.checkout), self.git("status", "--porcelain", cwd=self.checkout)),
                         (self.head, ""))

        # 4. The bind finds the index although the commit moved: the store is keyed by the tree it was built
        # for, the bind asks for the entry of these file contents, and tests are none of them.
        self.assertEqual(self.entries(), [tree])
        bound_path = self.notes / "bound.json"
        bind = mcp_server.bind_understanding(str(self.repository), str(converted), str(bound_path), str(self.state))
        self.assertEqual(bind["status"], "bound", bind)
        self.assertEqual(Path(bind["report_path"]).parent, self.store / tree)
        bound = json.loads(bound_path.read_text())
        block = bound["understanding"]
        self.assertEqual((block["provider"], block["tool"]), ("codegraph", understanding.TOOL))
        self.assertEqual(block["source"]["git_head"], self.git("rev-parse", "HEAD"))
        self.assertEqual({(item["source"], item["target"]): (item["counts"], item["from_init"], item["modules"])
                          for item in block["relations"]}, shapes.RELATIONS)
        # Nothing was built again for it, and a build asked for now is a new tree's (seconds): the bound
        # manifest stays current, since both entries are of the same files that are no tests.
        self.assertEqual(len(self.calls()), 2)  # the one build's two starts of the tool

        # 5. The plan of the bound manifest, with the state directory again: the same selection as the draft's,
        # the check reads the same index and no longer misses a bind.
        answer, plan, check = self.plan(bound_path, "plan.json")
        self.assertEqual((plan["selection"]["kept"], plan["understanding"]), (draft["selection"]["kept"], block))
        self.assertEqual((check["index"], check["bind_missing"]), ("read", {"holds": False, "state": "bound"}))
        self.assertEqual(check["manifest_sha256"], plan["manifest_sha256"])
        self.assertEqual(json.loads(Path(bind["report_path"]).read_text())["manifest_sha256"], plan["manifest_sha256"])
        self.assertEqual([(item["source"], item["target"]) for item in check["init_imports_removed_module"]],
                         [("shapes/__init__.py", "shapes/plugins/__init__.py")])

        # 6. The page of that plan, as it may be shared: the block's relations and counts, none of its files.
        page = self.notes / "plan.html"
        write_capability_view(plan, page)
        shown = json.loads(re.search(r'<script id="nanolize-data" type="application/json">(.*?)</script>',
                                     render_public_preview(page, "2030-01-02T03:04:05+00:00").decode(), re.S).group(1))
        self.assertEqual(shown["plan"]["understanding"]["relations"], block["relations"])
        self.assertEqual(shown["plan"]["manifest_sha256"], plan["manifest_sha256"])
        self.assertNotIn("files", shown["plan"]["understanding"].get("source", {}))

        # 7. A review of the bound manifest starts (the gate takes a bound manifest with checks), and its
        # receipt carries the scope check, made with the index of the same store.
        runner = self.base / "runner.py"
        runner.write_text("import sys\nsys.stdin.read()\n")
        argv = [sys.executable, str(runner), "{worktree}"]
        receipt = start_execution_review(self.repository, bound_path, self.state, runner_argv=argv, allow_execution=True,
                                         strategy="fixed", unattended=True, scope_check="report")
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        told = receipt["scope_check"]
        directory = self.state / "reviews" / receipt["review_id"]
        self.assertEqual((told["mode"], told["index"], told["path"]), ("report", "read", str(directory / "scope-check.json")))
        self.assertEqual(told["counts"]["bind_missing"], {"holds": False})
        self.assertEqual(told["counts"]["readiness"]["status"], "run")
        self.assertEqual(json.loads((directory / "scope-check.json").read_text())["report"]["bind_missing"]["state"], "bound")
        self.assertIn("from the import table and the structure index", (directory / "review.html").read_text())

        # 8. Submit: the controller of such a review makes the check of the submitted selection with that
        # index and keeps it with the job. (No worker is started here.)
        with patch.object(ExecutionController, "_start", return_value=None):
            controller = ExecutionController(self.repository, bound, self.state / "jobs", runner_argv=argv,
                                             allow_execution=True, strategy="fixed",
                                             scope_check={"mode": "report", "index": built["db_path"]})
            self.assertEqual(controller.plan["manifest_sha256"], plan["manifest_sha256"])
            job = controller.submit({"schema_version": 3, "manifest_sha256": plan["manifest_sha256"], "retain_percent": 50,
                                     "locked": [], "excluded": plan["excluded"]}, "request-1")
        record = json.loads((self.state / "jobs" / "jobs" / job["job_id"] / "scope-check.json").read_text())
        self.assertEqual((record["mode"], record["report"]["index"], record["report"]["bind_missing"]["state"]),
                         ("report", "read", "bound"))
        # The job that the controller made finds, from its own directory, the report the bind tool wrote beside
        # the index: what its authors are told of the original's references is read from there.
        found = job_structure.binding_report(self.state / "jobs" / "jobs" / job["job_id"], block)
        self.assertEqual(found, json.loads(Path(bind["report_path"]).read_text()))
        self.assertEqual(sum(len(sites) for sites in found["sites"].values()), bind["counts"]["fact_references"])
        # The store was read and never written by any of it: one entry, the index as it was built.
        self.assertEqual(self.entries(), [tree])
        self.assertEqual(codegraph_tool._sha256(built["db_path"]), built["db_sha256"])
        self.assertEqual(sorted(path.name for path in (self.store / tree).iterdir()),
                         [Path(bind["report_path"]).name, "codegraph.db", "codegraph.log", "receipt.json", "status.json"])
