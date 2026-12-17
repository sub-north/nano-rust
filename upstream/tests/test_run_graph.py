# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run page function graph: checks assigned per capability and results per round, without commands or output."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
import unittest
import unittest.mock
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from nanolize import run_dashboard as rd

SECRET = "SECRET-OUTPUT"
PRIVATE = "/private/runner/path"
PASSED = {"status": "passed", "exit_code": 0, "stdout_sha256": "0" * 64, "stderr_sha256": "0" * 64}


def failing(stdout):
    """A retained check whose original passed and whose candidate run failed: a regression."""
    return {"name": "core-tests", "status": "regressed", "baseline": PASSED,
            "current": {"status": "failed", "exit_code": 1, "stdout": stdout}}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def request(url, headers=None):
    try:
        response = urlopen(Request(url, headers=headers or {}), timeout=10)
    except HTTPError as error:
        response = error
    with response:
        return response.status, response.read(), response.headers


def fake_job(job):
    """Frozen plan, baseline and one finished plus one running round, as execution.py writes them."""
    save(job / "plan.json", {
        "capabilities": [
            {"id": "app", "label": "App", "parent": None, "files": []},
            {"id": "core", "label": "Core\nreading", "parent": "app", "required": True,
             "files": ["core.py", "/etc/passwd", "../outside.py"], "depends_on": ["app", "bad id!"],
             "features": [{"id": "core.0", "label": "Read keys", "description": "Return stored values"}]},
            {"id": "extra", "label": "Export", "parent": "app", "files": ["extra.py"]}],
        "excluded": ["extra"], "locked": [], "selection": {"kept": ["app", "core"]},
        "manifest": {"checks": [{"name": "core-tests", "capabilities": ["core"]},
                                {"name": "core-output", "compare": "output", "capabilities": ["core"]},
                                {"name": "mixed", "capabilities": ["core", "extra"]},
                                {"name": "extra-tests", "capabilities": ["extra"]}]},
        "checks": {
            "retained": [
                {"name": "core-tests", "role": "original", "compare": "exit", "capabilities": ["core"], "argv": [PRIVATE],
                 "test_nodes": ["tests/test_core.py::test_read", "tests/test_core.py::test_default", "/abs/t.py::x", "../x.py::y"]},
                {"name": "core-output", "role": "contract", "compare": "output", "capabilities": ["core"], "argv": [PRIVATE],
                 "test_nodes": []}],
            "needs_adaptation": [{"name": "mixed", "role": "original", "capabilities": ["core", "extra"], "argv": [PRIVATE],
                                  "test_nodes": ["tests/test_mixed.py"]}],
            "retired": [{"name": "extra-tests", "role": "original", "capabilities": ["extra"], "argv": [PRIVATE],
                         "test_nodes": ["tests/test_extra.py"]}]}})
    save(job / "public.json", {"status": "running", "phase": "repairing", "attempt": 2})
    save(job / "execution-readiness.json", {"coverage": {"uncovered_source_leaves": [], "mixed_checks": ["mixed"],
                                                         "usable_checks": ["core-tests", "core-output"]}})
    save(job / "baseline-result.json", {"checks": [
        {"name": "core-tests", "status": "passed", "stdout": SECRET + " " + PRIVATE},
        {"name": "core-output", "status": "passed"}, {"name": "mixed", "status": "not_run"},
        {"name": "extra-tests", "status": "not_run", "scope": "retired"}]})
    summary = ("FAILED tests/test_core.py::test_read - AssertionError: " + SECRET + "\n"
               "FAILED tests/other.py::test_elsewhere - not this check's file\nERROR /etc/passwd::x - absolute\n")
    save(job / "attempts" / "1" / "runner.json", {"phase": "initial", "argv": [PRIVATE]})
    save(job / "attempts" / "1" / "verification.json", {"status": "regressed", "checks": [
        failing(summary), {"name": "core-output", "status": "passed", "baseline": PASSED, "current": {**PASSED, "stdout": SECRET}},
        {"name": "mixed", "status": "unverified"}, {"name": "extra-tests", "status": "out_of_scope", "scope": "retired"},
        {"name": "undeclared", "status": "passed"}]})
    save(job / "attempts" / "1" / "repair.json", {"next_action": "behavior_repair"})
    (job / "attempts" / "2").mkdir()  # the next round is running and has no results yet


class FunctionGraphTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()
        (self.root / "core.py").write_text("VALUE = 1\n")
        for argv in [["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]]:
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.state = self.base / "state"

    def start(self):
        receipt = rd.start_run_dashboard(self.root, self.state)
        self.addCleanup(rd.stop_run_dashboard, self.state, receipt["run_id"])
        return receipt

    def test_graph_keeps_labels_files_and_test_ids_but_no_commands_or_output(self):
        job = self.base / "job"
        fake_job(job)
        graph = rd._function_graph(job)
        text = json.dumps(graph)
        for private in (SECRET, PRIVATE, "/etc/passwd", "../", "/abs/", "argv", "AssertionError", "other.py"):
            self.assertNotIn(private, text)
        nodes = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual(nodes["core"]["label"], "Core reading")
        self.assertEqual(nodes["core"]["files"], ["core.py"])
        self.assertEqual(nodes["core"]["depends_on"], ["app"])
        self.assertEqual(nodes["core"]["features"], [{"id": "core.0", "label": "Read keys", "description": "Return stored values"}])
        self.assertEqual((nodes["core"]["in_scope"], nodes["extra"]["in_scope"]), (True, False))
        checks = {check["name"]: check for check in graph["checks"]}
        self.assertEqual(checks["core-tests"]["tests"], ["tests/test_core.py::test_read", "tests/test_core.py::test_default"])
        self.assertEqual(checks["core-tests"]["tests_total"], 2)
        self.assertEqual(checks["core-tests"]["baseline"], "passed")
        # Never run on the original (it needs adaptation): no result, which is neither a pass nor a failure.
        self.assertEqual((checks["mixed"]["group"], checks["mixed"]["mixed"], checks["mixed"]["baseline"],
                          checks["mixed"]["baseline_status"]), ("needs_adaptation", True, "not_run", "not_run"))
        self.assertEqual(checks["extra-tests"]["group"], "retired")
        first, running = graph["rounds"]
        self.assertEqual(first["checks"]["core-tests"], {"status": "failed", "failed_tests": ["tests/test_core.py::test_read"]})
        self.assertEqual(first["checks"]["core-output"], {"status": "passed"})
        self.assertEqual(first["checks"]["mixed"], {"status": "untested"})
        self.assertEqual(first["checks"]["extra-tests"], {"status": "retired"})
        self.assertNotIn("undeclared", first["checks"])
        self.assertEqual((first["mode"], first["decision"], first["complete"]), ("initial", "behavior_repair", True))
        self.assertEqual((running["n"], running["checks"], running["complete"], running["rejected"]), (2, {}, False, False))
        self.assertEqual(graph["job"], {"status": "running", "phase": "repairing", "attempt": 2})
        self.assertFalse(graph["truncated"])
        save(job / "attempts" / "2" / "rejection.json", {"reason": "generated_tests"})
        self.assertTrue(rd._function_graph(job)["rounds"][1]["rejected"], "a rejected round is not the running one")

    def test_the_graph_reads_the_same_leaf_coverage_as_the_freeze_gate(self):
        job = self.base / "job"
        fake_job(job)
        baseline = json.loads((job / "baseline-result.json").read_text())
        baseline["leaf_coverage"] = {"status": "blocked", "missing": ["core"], "exempted": [], "valid": [],
                                     "why_missing": {"core": ["private_structure", "no such code!"]}}
        save(job / "baseline-result.json", baseline)
        nodes = {node["id"]: node for node in rd._function_graph(job)["nodes"]}
        self.assertEqual((nodes["core"]["leaf_test"], nodes["core"]["leaf_test_problems"]), ("missing", ["private_structure"]))
        self.assertIsNone(nodes["app"]["leaf_test"])

    CONFIG = {"max_attempts": None, "max_optimization_attempts": 3, "runner_timeout": 3600, "job_timeout": 7200,
              "created_epoch": 100.0, "deadline_epoch": 7300.0, "runner_argv": [PRIVATE]}

    def test_a_comparison_over_the_general_bound_of_records_is_read(self):
        # detectron2, a full run: comparisons of 34 MB, over the 32 MiB every record was read with. The job read
        # them from its ledger without a bound and went on; the page's data answered 503 from then on and the
        # status tool failed. A comparison is read with a bound of its own.
        from nanolize import records
        job = self.base / "job"
        fake_job(job)
        path = job / "attempts" / "1" / "verification.json"
        save(path, {**json.loads(path.read_text()), "padding": "x" * records.MAX_RECORD_BYTES})
        with self.assertRaises(records.RecordTooLarge):
            rd._maybe(path)  # as every reader of it read it
        first = rd._job_progress(job, self.CONFIG)["attempts"][0]
        self.assertEqual((first["verification"]["status"], first["verification"]["checks"]["failed"]), ("regressed", 1))
        self.assertNotIn("unreadable", first["verification"])
        self.assertEqual(rd._function_graph(job)["rounds"][0]["checks"]["core-tests"]["status"], "failed")

    def test_a_comparison_too_large_to_read_is_named_so_and_the_rest_of_the_job_is_shown(self):
        job = self.base / "job"
        fake_job(job)
        report = json.loads((job / "attempts" / "1" / "verification.json").read_text())
        before = rd._job_progress(job, self.CONFIG)
        save(job / "attempts" / "2" / "runner.json", {"phase": "behavior_repair"})
        screen = save(job / "attempts" / "2" / "targeted-verification.json", {**report, "verification_scope": "targeted"})
        full = save(job / "attempts" / "2" / "verification.json", {**report, "status": "checks_passed"})
        large = lambda path: {"reason": "too_large", "bytes": path.stat().st_size}
        with unittest.mock.patch.object(rd, "MAX_COMPARISON_BYTES", full.stat().st_size - 1):
            progress = rd._job_progress(job, self.CONFIG)
            graph = rd._function_graph(job)
        first, second = progress["attempts"]
        # Nothing of the record was read: it has no status and no count, and it says why. It is the round's
        # comparison all the same: no page takes the one before it for the last.
        self.assertEqual(second["verification"], {"status": None, "scope": "full", "checks": {}, "budget_status": None,
                                                  "size": {"complete": False}, "ledger": {"complete": False},
                                                  "unreadable": large(full)})
        self.assertEqual((second["screen"]["scope"], second["screen"]["unreadable"]), ("targeted", large(screen)))
        # Everything else of the job is as it was: the first round, the freeze, the counters.
        self.assertEqual(first, before["attempts"][0])
        self.assertEqual((progress["freeze"], progress["counters"]), (before["freeze"], before["counters"]))
        one, two = graph["rounds"]
        self.assertEqual(one["checks"]["core-tests"]["status"], "failed")
        self.assertEqual((two["n"], two["checks"], two["status"], two["complete"], two["unreadable"]),
                         (2, {}, None, True, large(full)))
        self.assertNotIn("unreadable", one)
        # The record is whole, and read where its bound allows (what was made of a file's version is kept, so the
        # page's memory of it is dropped first): the marker was the bound's, not the record's.
        rd._CACHE.clear()
        self.assertEqual(rd._job_progress(job, self.CONFIG)["attempts"][1]["verification"]["status"], "checks_passed")

    def test_a_comparison_that_is_a_link_or_corrupt_is_still_a_failure(self):
        # Only its size lets a page go on without a comparison. A link is refused for safety, and a record that
        # cannot be parsed is a real fault (records are written whole): both surface, as they did.
        job = self.base / "job"
        fake_job(job)
        report = job / "attempts" / "1" / "verification.json"
        (job / "attempts" / "2" / "verification.json").symlink_to(report)
        for read in (lambda: rd._job_progress(job, self.CONFIG), lambda: rd._function_graph(job)):
            with self.assertRaisesRegex(ValueError, r"^verification\.json is a link$") as refused:
                read()
            self.assertNotIsInstance(refused.exception, rd.RecordTooLarge)
        (job / "attempts" / "2" / "verification.json").unlink()
        (job / "attempts" / "2" / "verification.json").write_text("{\"status\": \"checks_pa")
        for read in (lambda: rd._job_progress(job, self.CONFIG), lambda: rd._function_graph(job)):
            with self.assertRaisesRegex(ValueError, "not valid JSON"):
                read()

    def test_a_graph_beyond_the_page_limits_says_it_is_truncated(self):
        job = self.base / "job"
        fake_job(job)
        plan = json.loads((job / "plan.json").read_text())
        plan["checks"]["retained"] += [{"name": f"c{index}", "capabilities": ["core"]} for index in range(rd.MAX_GRAPH_CHECKS)]
        save(job / "plan.json", plan)
        graph = rd._function_graph(job)
        self.assertEqual((len(graph["checks"]), graph["truncated"]), (rd.MAX_GRAPH_CHECKS, True))
        plan["checks"]["retained"] = [{"name": "wide", "capabilities": [f"cap{index}" for index in range(101)]}]
        save(job / "plan.json", plan)
        self.assertTrue(rd._function_graph(job)["truncated"], "a check's capability list was cut to 100")

    def test_graph_keeps_every_check_name_the_planned_scope_and_unusable_baselines(self):
        job = self.base / "job"
        fake_job(job)
        plan = json.loads((job / "plan.json").read_text())
        long_name = "slow " * 40 + "suite"
        plan["capabilities"].append({"id": "extra-csv", "label": "CSV export", "parent": "extra", "files": []})
        # Removal follows children and dependents; the explicit exclusion names only the parent.
        plan["selection"] = {"kept": ["app", "core"], "removed": ["extra", "extra-csv"]}
        plan["checks"]["retained"] += [
            {"name": "core tests (slow)", "role": "original", "compare": "exit", "capabilities": ["core"], "argv": [PRIVATE]},
            {"name": long_name, "role": "original", "compare": "exit", "capabilities": ["core"], "argv": [PRIVATE]},
            {"name": "bell\x07name", "role": "original", "compare": "output", "capabilities": ["core"], "argv": [PRIVATE]}]
        plan["manifest"]["checks"].append({"name": "core tests (slow)", "capabilities": ["core"]})
        save(job / "plan.json", plan)
        baseline = json.loads((job / "baseline-result.json").read_text())
        baseline["checks"] += [{"name": "core tests (slow)", "status": "timed_out"},
                               {"name": long_name, "status": "passed"},
                               {"name": "bell\x07name", "status": "passed",
                                "stability": {"runs": 2, "exit_stable": True, "output_stable": False}}]
        baseline["checks"][1]["stability"] = {"runs": 2, "exit_stable": True, "output_stable": True}
        baseline["issues"] = [{"code": "flaky_baseline_check", "checks": ["core-output"]}]
        save(job / "baseline-result.json", baseline)
        targeted = {"status": "regressed", "verification_scope": "targeted", "checks": [
            {"name": "core tests (slow)", "status": "regressed", "baseline": {"status": "timed_out"},
             "current": {"status": "failed", "exit_code": 1}}, {"name": long_name, "status": "passed"}]}
        save(job / "attempts" / "2" / "verification.json", targeted)
        graph = rd._function_graph(job)
        nodes = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual({key: node["in_scope"] for key, node in nodes.items()},
                         {"app": True, "core": True, "extra": False, "extra-csv": False})
        checks = {check["name"]: check for check in graph["checks"]}
        shortened = [name for name in checks if name.startswith("slow slow")]
        self.assertEqual(len(shortened), 1)
        self.assertLessEqual(len(shortened[0]), 160)
        self.assertNotIn("\x07", json.dumps(graph))
        self.assertEqual(checks["core tests (slow)"]["baseline"], "failed", "a timed-out original is a failing baseline")
        self.assertEqual(checks["core tests (slow)"]["baseline_status"], "timed_out")
        self.assertEqual(checks[shortened[0]]["baseline"], "passed")
        self.assertEqual(checks["core-output"]["baseline"], "unstable", "a flaky output oracle is not a pass")
        self.assertEqual([check["baseline"] for name, check in checks.items() if name.startswith("bell")], ["unstable"])
        screen = graph["rounds"][1]
        self.assertFalse(screen["complete"], "a failed targeted screen saved as verification.json is not a full run")
        self.assertEqual(screen["checks"]["core tests (slow)"]["status"], "untested", "its original timed out: a gap")
        self.assertEqual(screen["checks"][shortened[0]]["status"], "passed")

    def test_verbose_pytest_failures_are_named_in_the_round(self):
        job = self.base / "job"
        fake_job(job)
        verbose = ("tests/test_core.py::test_read FAILED [ 50%]\ntests/test_core.py::test_default PASSED [100%]\n"
                   "_____ test_read _____\nE   AssertionError: " + SECRET + "\n")
        save(job / "attempts" / "1" / "verification.json", {"status": "regressed", "checks": [failing(verbose)]})
        first = rd._function_graph(job)["rounds"][0]
        self.assertEqual(first["checks"]["core-tests"], {"status": "failed", "failed_tests": ["tests/test_core.py::test_read"]})
        self.assertNotIn(SECRET, json.dumps(first), "only ids reach the page, never the error text")

    def test_a_new_round_does_not_reread_earlier_reports(self):
        # Before: each rebuild parsed every round's verification.json again (about 11 MB each in a real job).
        job = self.base / "job"
        fake_job(job)
        first = job / "attempts" / "1" / "verification.json"
        save(first, {"status": "regressed", "checks": [failing("tests/test_core.py::test_read FAILED [ 50%]\n")]})
        rd._function_graph(job)
        save(job / "attempts" / "2" / "verification.json", {"status": "passed", "checks": []})
        reads, read = [], rd._maybe
        with unittest.mock.patch.object(rd, "_maybe", side_effect=lambda path: reads.append(Path(path)) or read(path)):
            graph = rd._function_graph(job)
        self.assertNotIn(first, reads)
        self.assertEqual(graph["rounds"][0]["checks"]["core-tests"]["status"], "failed")
        self.assertEqual(len(graph["rounds"]), 2)

    def test_stage_02_counts_what_the_plan_kept(self):
        config = {"selection": {"excluded": ["extra"], "retain_percent": 40},
                  "manifest": {"capabilities": [{"id": key, "label": key.title()} for key in ("app", "core", "extra", "extra-csv")]}}
        self.assertEqual(rd._selection(config)["excluded"], [{"id": "extra", "label": "Extra"}])
        self.assertNotIn("kept", rd._selection(config), "without the frozen plan only explicit exclusions are known")
        job = self.base / "job"
        save(job / "plan.json", {"selection": {"kept": ["app", "core"], "removed": ["extra", "extra-csv"]}})
        chosen = rd._selection(config, rd._plan_scope(job))
        self.assertEqual((chosen["total"], chosen["kept"]), (4, 2))
        self.assertEqual((chosen["also_removed"], chosen["also_removed_total"]), ([{"id": "extra-csv", "label": "Extra-Csv"}], 1))
        # Nothing is required here, so the core preset keeps nothing and every kept choice was added.
        self.assertEqual(chosen["beyond_core"], [{"id": "app", "label": "App"}, {"id": "core", "label": "Core"}])
        config["manifest"]["capabilities"][0]["required"] = True
        self.assertEqual(rd._selection(config, rd._plan_scope(job))["beyond_core"], [{"id": "core", "label": "Core"}])
        # Only 50 names are listed; the totals say how many more there are.
        config["manifest"]["capabilities"] += [{"id": f"x{index}", "label": "X"} for index in range(60)]
        save(job / "plan.json", {"selection": {"kept": ["app", "core"], "removed": [f"x{index}" for index in range(60)]}})
        chosen = rd._selection(config, rd._plan_scope(job))
        self.assertEqual((len(chosen["also_removed"]), chosen["also_removed_total"]), (50, 60))
        self.assertIsNone(rd._plan_scope(self.base / "missing"))

    def test_a_designed_check_is_shown_with_the_names_of_its_tests_and_scenario_cases(self):
        job = self.base / "job"
        fake_job(job)
        self.assertEqual([check["named"] for check in rd._function_graph(job)["checks"]], [[], [], [], []], "no design yet")
        # What a test design recorded of each file it accepted or kept as a pinned check: the check made from
        # the file, and the file's test functions (a scenario file's cases) by name. No model wrote them.
        save(job / "designed-tests.json", {"schema_version": 1, "accepted": [
            {"path": "tests/designed/test_mixed.py", "capability": "core", "check": "mixed",
             "names": ["test_keeps_zero", "TestReader::test_reads_nested_keys", "test_keeps_zero", "", 7, "x\x1b[31m"]},
            {"path": "tests/designed/scenario_mixed.py", "capability": "core", "check": "mixed", "scenario": True, "cases": 2,
             "names": ["empty_input_prints_usage", "two_files_are_merged"]},
            {"path": "/abs/test_x.py", "check": "mixed", "names": ["test_absolute"]},
            {"path": "../test_x.py", "check": "mixed", "names": ["test_outside"]},
            {"path": "tests/designed/test_other.py::test_one", "check": "mixed", "names": ["test_inner"]},
            {"path": "tests/designed/test_none.py", "check": "unknown-check", "names": ["test_of_no_check_in_the_graph"]},
            {"path": "tests/designed/test_plain.py", "check": "core-output"}, "bad"],
            "pinned": [{"path": "tests/designed/test_pinned.py", "capability": "extra", "check": "extra-tests",
                        "names": ["test_export_writes_a_header"]}],
            "rejected": [{"path": "tests/designed/test_refused.py", "check": "mixed", "names": ["test_never_shown"]}]})
        graph = rd._function_graph(job)
        named = {check["name"]: check["named"] for check in graph["checks"]}
        self.assertEqual(named["mixed"], [
            "tests/designed/test_mixed.py::test_keeps_zero", "tests/designed/test_mixed.py::TestReader::test_reads_nested_keys",
            "tests/designed/scenario_mixed.py::empty_input_prints_usage", "tests/designed/scenario_mixed.py::two_files_are_merged"])
        self.assertEqual(named["extra-tests"], ["tests/designed/test_pinned.py::test_export_writes_a_header"])
        self.assertEqual((named["core-output"], named["core-tests"]), ([], []))
        text = json.dumps(graph)
        for absent in ("test_of_no_check_in_the_graph", "test_never_shown", "test_absolute", "test_outside", "test_inner"):
            self.assertNotIn(absent, text)
        self.assertFalse(any("notes" in check for check in graph["checks"]))  # no sentence about what a test pins
        with unittest.mock.patch.object(rd, "MAX_TEST_NAMES", 1):
            self.assertEqual(sum(len(check["named"]) for check in rd._function_graph(job)["checks"]), 1, "a graph's names are bounded")
        # A plan of an earlier version held facts of tests and the job a record of them: neither is read.
        plan = json.loads((job / "plan.json").read_text())
        plan["manifest"]["knowledge"] = {"contracts": [{"id": "fact.1", "statement": "A stored value is returned.",
                                                        "tested_by": ["core-tests"], "cases": ["tests/test_core.py::test_read"]}]}
        save(job / "plan.json", plan)
        save(job / "test-facts.json", {"entries": [{"check": "core-tests", "facts": [
            {"statement": "A key that is not stored takes the default.", "tests": ["tests/test_core.py::test_default"]}]}]})
        self.assertNotIn("A stored value is returned.", json.dumps(rd._function_graph(job)))
        self.assertNotIn("takes the default", json.dumps(rd._function_graph(job)))
        # The graph's version follows the design's record, so a page that has it asks again.
        before = rd._graph_version(job)
        save(job / "designed-tests.json", {"schema_version": 1, "accepted": []})
        self.assertNotEqual(rd._graph_version(job), before)
        after = rd._graph_version(job)
        save(job / "test-facts.json", {"entries": []})
        self.assertEqual(rd._graph_version(job), after)  # a record of test facts is nothing the graph follows

    def test_a_job_that_has_not_planned_yet_shows_the_selection_it_was_submitted_with(self):
        job = self.base / "job"
        save(job / "public.json", {"status": "running", "phase": "controller"})
        self.assertEqual((rd._function_graph(job)["nodes"], rd._function_graph(job)["provisional"]), ([], False), "no record at all")
        save(job / "config.json", {"runner_argv": [PRIVATE], "selection": {"excluded": ["extra"], "locked": ["core"]}, "manifest": {
            "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                             {"id": "core", "label": "Core", "parent": "app", "paths": ["core.py", "/etc/passwd"]},
                             {"id": "extra", "label": "Export", "parent": "app", "paths": ["extra.py"]},
                             {"id": "extra.csv", "label": "CSV", "parent": "extra"},
                             {"id": "loop-a", "label": "A", "parent": "loop-b"}, {"id": "loop-b", "label": "B", "parent": "loop-a"}, "bad"],
            "checks": [{"name": "core-tests", "capabilities": ["core"], "argv": [PRIVATE], "test_nodes": ["tests/test_core.py::test_read"]},
                       {"name": "mixed", "capabilities": ["core", "extra"], "argv": [PRIVATE]},
                       {"name": "extra-tests", "capabilities": ["extra", "extra.csv"], "argv": [PRIVATE]},
                       {"name": "global", "capabilities": [], "argv": [PRIVATE]}, {"name": "malformed", "capabilities": 5}],
}})
        graph = rd._function_graph(job)
        self.assertTrue(graph["provisional"])
        self.assertNotIn(PRIVATE, json.dumps(graph))
        nodes = {node["id"]: node for node in graph["nodes"]}
        # Out of scope: what was excluded and everything under it. A parent cycle ends the walk.
        self.assertEqual({key: node["in_scope"] for key, node in nodes.items()},
                         {"app": True, "core": True, "extra": False, "extra.csv": False, "loop-a": True, "loop-b": True})
        self.assertEqual((nodes["core"]["files"], nodes["core"]["locked"], nodes["app"]["required"]), (["core.py"], True, True))
        # A check is out of scope only when every capability it names is (one that names none is the
        # whole project's); none has a baseline yet.
        self.assertEqual([(check["name"], check["group"], check["baseline"]) for check in graph["checks"]],
                         [("core-tests", "retained", None), ("mixed", "retained", None), ("global", "retained", None),
                          ("malformed", "retained", None), ("extra-tests", "retired", None)])
        self.assertEqual((graph["checks"][0]["tests"], graph["checks"][0]["named"]), (["tests/test_core.py::test_read"], []))
        self.assertEqual(graph["rounds"], [])
        # The plan, once frozen, is the graph.
        fake_job(job)
        self.assertFalse(rd._function_graph(job)["provisional"])
        self.assertEqual(rd._function_graph(job)["checks"][2]["group"], "needs_adaptation")

    def test_a_malformed_plan_still_yields_a_graph(self):
        job_dir = self.base / "job"
        save(job_dir / "plan.json", {"capabilities": [{"id": "a", "label": "A", "files": 5, "features": "x"}],
                                     "checks": {"retained": "bad", "retired": [{"name": "c", "test_nodes": 7}]}})
        save(job_dir / "execution-readiness.json", {"coverage": ["not", "an", "object"]})
        save(job_dir / "baseline-result.json", {"checks": {"c": "not a list"}, "issues": "bad"})
        save(job_dir / "attempts" / "1" / "verification.json", {"checks": 3})
        graph = rd._function_graph(job_dir)
        self.assertEqual([(node["id"], node["files"], node["features"]) for node in graph["nodes"]], [("a", [], [])])
        self.assertEqual([(check["name"], check["tests"]) for check in graph["checks"]], [("c", [])])
        self.assertEqual(graph["rounds"][0]["checks"], {})

    def test_graph_follows_the_linked_job_and_skips_unchanged_versions(self):
        run_id = self.start()["run_id"]
        self.assertEqual(rd.function_graph(self.state, run_id), {"schema_version": 1, "available": False, "version": "none"})
        self.assertIsNone(rd.function_graph(self.state, run_id, "none"))
        review_id = uuid.uuid4().hex
        review = self.state / "reviews" / review_id
        save(review / "owner.json", {"execution_state_root": str((self.state / "jobs").resolve()), "owner_profile": "owner"})
        save(review / "receipt.json", {"status": "ready", "url": "http://127.0.0.1:9"})
        rd.record_run_progress(self.state, run_id, "scope", "active", review_id=review_id)
        job_id = uuid.uuid4().hex
        job = self.state / "jobs" / "jobs" / job_id
        save(job / "config.json", {"owner_profile": "owner", "created_epoch": time.time() + 5, "runner_argv": [PRIVATE]})
        fake_job(job)
        graph = rd.function_graph(self.state, run_id)
        self.assertEqual((graph["available"], graph["job_id"]), (True, job_id))
        self.assertNotIn(PRIVATE, json.dumps(graph))
        self.assertIsNone(rd.function_graph(self.state, run_id, graph["version"]))
        save(job / "attempts" / "2" / "verification.json", {"status": "checks_passed", "checks": [
            {"name": "core-tests", "status": "passed", "baseline": PASSED, "current": PASSED}]})
        changed = rd.function_graph(self.state, run_id, graph["version"])
        self.assertNotEqual(changed["version"], graph["version"])
        self.assertEqual(changed["rounds"][1]["checks"]["core-tests"], {"status": "passed"})

    def test_page_loads_the_panel_and_unchanged_polls_get_304(self):
        receipt = self.start()
        # The receipt's link is the page with its key; the page gives the cookie its data is served for.
        url = receipt["url"].partition("/?key=")[0]
        status, _, headers = request(receipt["url"])
        self.assertEqual(status, 200)
        cookie = {"Cookie": headers["Set-Cookie"].split(";", 1)[0]}
        status, page, _ = request(url + "/detail", cookie)  # the run page; the link opens the overview
        self.assertEqual(status, 200)
        status, body, headers = request(url + "/run-graph.js")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/javascript"))
        self.assertIn("script-src 'self'", headers["Content-Security-Policy"])
        self.assertIn(b"NanolizeRunGraph", body)
        self.assertEqual(request(url + "/api/graph")[0], 401)  # whoever only reaches the port is told nothing
        status, body, _ = request(url + "/api/graph", cookie)
        self.assertEqual((status, json.loads(body)), (200, {"schema_version": 1, "available": False, "version": "none"}))
        status, body, _ = request(url + "/api/graph", {**cookie, "If-None-Match": '"none"'})
        self.assertEqual((status, body), (304, b""))
        status, _, _ = request(url + "/api/graph", {**cookie, "Host": "attacker.example"})
        self.assertEqual(status, 403)
        self.assertIn(b'<div id="detail-graph" class="fgraph" hidden></div>', page)
        # The panel reuses the dashboard script's strings and helpers, so it must load second.
        # test_run_dashboard keeps the Chinese page's markup identical to this one.
        self.assertLess(page.index(b'<script src="/run-dashboard.js"></script>'), page.index(b'<script src="/run-graph.js"></script>'))


if __name__ == "__main__":
    unittest.main()
