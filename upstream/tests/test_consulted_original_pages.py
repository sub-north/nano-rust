# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A whole job with scripted runners, read as its owner reads it afterwards (no model).

The author may read the original's source from its first call, and no step writes test facts. What
that leaves for the author, the owner's run page and the delivered report, in one job that designs
a test for a leaf without a check:

- the knowledge an author is given holds what the graph states and no fact of a test;
- the owner's run page names the designed check's tests, and those names are in nothing the author
  was given;
- the delivery declares that original source was lent, and its report says so once for the whole
  delivery and states what each author call was lent;
- nothing of the fact step is left in the job's records.
"""
import json
import sys
import unittest
from pathlib import Path

import test_execution as execution_fixture
import test_graph_contract as graph
import test_leaf_test_design as design_fixture
from nanolize import run_dashboard, source_reference


class RehearsalTests(unittest.TestCase):
    setUp = execution_fixture.ExecutionTests.setUp
    git = execution_fixture.ExecutionTests.git
    write_runner = execution_fixture.ExecutionTests.write_runner
    controller = execution_fixture.ExecutionTests.controller
    selection = execution_fixture.ExecutionTests.selection
    wait = execution_fixture.ExecutionTests.wait
    private = execution_fixture.ExecutionTests.private

    def job(self):
        """A job on a graph-contract manifest whose leaf ``extra`` has no check: a scripted designer
        writes its test, the fixture's author writes ``core`` alone."""
        (self.base / "facts.py").write_text(design_fixture.RUNNER)
        (self.root / "bin").mkdir()
        (self.root / "bin/pytest").write_text(design_fixture.FAKE_PYTEST)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A pytest runner")
        for node in self.manifest["capabilities"]:
            if node["id"] == "core":
                node["interface"] = ["Public callable core.read(config, key, default)"]
            elif node["id"] == "extra":
                node["interface"] = ["Public callable extra.export(value)"]
        self.manifest["checks"] = [check for check in self.manifest["checks"] if check["capabilities"] == ["core"]]
        designer = [sys.executable, "-B", str(self.base / "facts.py"), "job", "{result_path}", str(self.base / "job.log")]
        template = {"argv": [sys.executable, "-B", "bin/pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "."}}
        controller = self.controller(check_validation={**graph.POLICY, "strict": False, "runner_argv": designer,
                                                       "budget_seconds": 1200, "test_template": template})
        return self.wait(controller, controller.submit({**self.selection(controller), "excluded": []}, "rehearsal"),
                         timeout=180)

    def test_a_job_leaves_no_fact_names_its_designed_tests_for_the_owner_alone_and_reports_what_was_lent(self):
        result = self.job()
        self.assertIn(result["status"], ("delivered_with_failures", "completed_with_gaps", "succeeded"), result.get("error"))
        directory = self.private(result, ".")
        # The knowledge: what the graph states, in the plan and in the author's package. No fact of a test.
        plan = json.loads(self.private(result, "plan.json").read_text())
        records = plan["manifest"]["knowledge"]["contracts"]
        self.assertTrue(records)
        self.assertFalse([item["id"] for item in records
                          if item["id"].startswith("fact.") or "tested_by" in item or "cases" in item])
        self.assertFalse([check["name"] for check in plan["manifest"]["checks"] if check.get("knowledge_ids")])
        package = self.private(result, "authoring/.nanolize-rewrite/knowledge")
        given = [json.loads(line) for line in (package / "contracts.jsonl").read_text().splitlines() if line.strip()]
        self.assertEqual({item["kind"] for item in given}, {"behavior", "interface"})
        self.assertTrue(all(item["id"].startswith(("c-", "i-")) for item in given), [item["id"] for item in given])
        for name in ("test-facts.json", "fact-gaps.json"):
            self.assertFalse(self.private(result, name).exists(), name)
        # The owner's page: the designed check with the names of its tests, as the design recorded them.
        record = json.loads(self.private(result, "designed-tests.json").read_text())
        accepted = record["accepted"][0]
        self.assertTrue(accepted["names"], "the design records a designed file's test functions")
        graph_view = run_dashboard._function_graph(directory)
        shown = next(check for check in graph_view["checks"] if check["name"] == accepted["check"])
        self.assertEqual(shown["named"], [accepted["path"] + "::" + name for name in accepted["names"]])
        self.assertNotIn("notes", shown)
        # None of those names is in anything the author was given: its workspace's control files, the
        # knowledge, the feedback of its calls and the prompts it was started with.
        control = self.private(result, "authoring/.nanolize-rewrite")
        read = [path for path in control.rglob("*") if path.is_file()]
        self.assertTrue(read)
        for path in read:
            text = path.read_text(errors="replace")
            for name in accepted["names"]:
                self.assertNotIn(name, text, str(path.relative_to(control)))
            self.assertNotIn(accepted["path"], text, str(path.relative_to(control)))
        # The delivery: original source was lent, call by call, and the report says so in numbers.
        delivered = result["result"]
        self.assertEqual(delivered["source_access_boundary"], "original_source_lent_read_only_not_os_sandbox")
        lent = source_reference.granted(directory)
        self.assertTrue(lent and lent["author_calls"] >= 1 and lent["calls"], lent)
        self.assertEqual(delivered["source_reference"], lent)
        self.assertNotIn("draft_import", delivered)  # a single job took no draft job's code
        site = Path(json.loads(self.private(result, "report-site.json").read_text())["site_dir"])
        data = json.loads((site / "data.json").read_text())
        consulted = data["summary"]["source_consulted"]
        self.assertEqual((consulted["author_calls"], consulted["files"], len(consulted["calls"])),
                         (lent["author_calls"], lent["files"], len(lent["calls"])))
        self.assertEqual([(call["job"], call["files"]) for call in consulted["calls"]],
                         [("main", call["files"]) for call in lent["calls"]])
        self.assertTrue(all(set(call) == {"job", "mode", "files", "omitted", "opened", "overlap_percent"}
                            for call in consulted["calls"]))
        said = [line for line in data["methodology"] if "could read the original's source of every checked capability" in line]
        self.assertEqual(len(said), 1)
        # The published site names no test of the designed check, no call, and marks no check for facts.
        for name in ("data.json", "evidence.json", "index.html"):
            text = (site / name).read_text()
            for private in accepted["names"]:
                self.assertNotIn(private, text, name)
            self.assertNotIn("facts_given", text, name)
            for call in lent["calls"]:
                self.assertNotIn(str(call["call"]), text, name)
        # The run page says what the workspace is and what was lent, and marks no earlier version.
        progress = run_dashboard._job_progress(directory, json.loads(self.private(result, "config.json").read_text()))
        self.assertEqual(progress["freeze"]["authoring"]["source_reference"],
                         {"author_calls": lent["author_calls"], "files": lent["files"]})
        self.assertNotIn("earlier_version", progress)
        self.assertNotIn("fact_calls", progress["freeze"])


if __name__ == "__main__":
    unittest.main()
