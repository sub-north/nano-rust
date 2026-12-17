# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The record of the original checks a conversion leaves out of acceptance: what the converter writes
into the manifest, how one test of a file is read apart from its neighbours, and the job's record of
the state each test ends in."""
import ast
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import test_execution as execution_fixture
import test_graph_contract as project
import test_job_contract as contract_fixture
from nanolize import capabilities, graph_contract, original_checks
from nanolize.job_tools import contract

MIXED = (
    "import os\nimport pytest\nfrom pkg import Reader, limit, read\nfrom pkg._util import clamp\n\nLOW = 0\nHIGH = clamp(50)\n\n"
    "pytest.importorskip('os')\n\n\n"
    "def helper(value):\n    return clamp(value)\n\n\n"
    "@pytest.fixture\ndef config():\n    return {'a': LOW + 1}\n\n\n"
    "@pytest.fixture\ndef test_data():\n    return 1\n\n\n"
    "def test_clamp():\n    assert clamp(99) == 10\n\n\n"
    "def test_limit():\n    assert limit(99) == 10\n\n\n"
    "def test_through_helper():\n    assert helper(3) == 3\n\n\n"
    "def test_read(config):\n    assert read(config, 'a') == 1\n\n\n"
    "def test_constant():\n    assert HIGH == 10\n\n\n"
    "class TestReader:\n    def setup_method(self):\n        self.value = 3\n\n"
    "    def test_public(self):\n        assert limit(self.value) == 3\n\n"
    "    def test_private(self):\n        reader = Reader('x')\n        assert reader._hidden() is None\n")


class ConversionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-original-")
        self.addCleanup(temporary.cleanup)
        self.root = project.repository(temporary.name, {**project.PACKAGE, "tests/test_util.py": MIXED})
        # The record of a check that leaves whole (--no-recover). A conversion that takes the check
        # apart by test function records where each test went instead (test_recovered_tests).
        self.graph, self.report = graph_contract.convert(self.root, project.MANIFEST, recover=False)

    def judged(self):
        (entry,) = self.graph["original_checks"]
        return {test["id"].split("::", 1)[1]: test["coupled"] for test in entry["tests"]}

    def test_a_check_that_is_left_out_is_recorded_in_the_manifest_with_its_entry_and_its_tests(self):
        # tqdm: 136 original cases left acceptance with five checks and only a conversion report said so;
        # nothing after it read the report, and two jobs ended succeeded with public behaviour changed.
        (entry,) = self.graph["original_checks"]
        self.assertEqual((entry["name"], entry["left_out"], entry["files"], entry["names"]),
                         ("util tests", "private_structure", ["tests/test_util.py"], ["pkg._util.clamp"]))
        # The owner's entry, as a replay will run it; it is no check of the manifest any more.
        self.assertEqual(entry["check"]["argv"], ["python", "-m", "pytest", "tests/test_util.py"])
        self.assertEqual(entry["check"]["capabilities"], ["util"])
        self.assertNotIn("util tests", [check["name"] for check in self.graph["checks"]])
        self.assertEqual(self.report["checks_left_out"], {"util tests": ["pkg._util.clamp"]})
        self.assertEqual(self.report["original_checks"], {"checks": 1, "tests": 7, "public_tests": 3})

    def test_each_test_of_a_left_out_file_is_judged_by_what_it_stands_on_alone(self):
        # One private import at the top of a file is no reason to call every test of the file coupled:
        # a test is read with the imports, assignments, helpers and fixtures it uses, and no others.
        self.assertEqual(self.judged(), {
            "test_clamp": True,            # calls the private function it imported
            "test_limit": False,           # the public name only
            "test_through_helper": True,   # a helper of the file calls the private function
            "test_read": False,            # a fixture taken by its parameter's name, and a constant of the file
            "test_constant": True,         # a constant of the file is made with the private function
            "TestReader::test_public": False,
            "TestReader::test_private": True})  # an instance's private method: inferred, and still no public test

    def test_a_fixture_named_like_a_test_is_no_test_and_a_unittest_case_is_one_whatever_it_is_called(self):
        self.assertNotIn("test_data", self.judged())
        tree = ast.parse("import unittest\n\n\nclass Cases(unittest.TestCase):\n    def test_one(self):\n        pass\n\n"
                         "    def helper(self):\n        pass\n\n\nclass Helper:\n    def test_two(self):\n        pass\n")
        self.assertEqual([name for name, _, _ in original_checks.functions(tree)], ["Cases::test_one"])

    def test_the_record_travels_into_the_plan_and_a_manifest_without_it_is_the_manifest_it_was(self):
        plan = capabilities.plan_capabilities(self.root, self.graph, excluded=[])
        (planned,), (written,) = plan["manifest"]["original_checks"], self.graph["original_checks"]
        self.assertEqual({key: planned[key] for key in ("name", "files", "left_out", "names", "tests")},
                         {key: written[key] for key in ("name", "files", "left_out", "names", "tests")})
        # Its check is normalized as a check of the manifest is: what a replay runs is complete.
        self.assertEqual((planned["check"]["argv"], planned["check"]["compare"], planned["check"]["role"]),
                         (written["check"]["argv"], "exit", "original"))
        # Converted again, the record stays; nothing new is left out of an already converted manifest.
        again, report = graph_contract.convert(self.root, self.graph)
        self.assertEqual(again["original_checks"], self.graph["original_checks"])
        self.assertEqual(capabilities.plan_capabilities(self.root, plan["manifest"], excluded=[])["manifest"], plan["manifest"])
        self.assertNotIn("original_checks", report)
        # No check left: no key, and the plan is the plan it was before there was such a record.
        kept, report = graph_contract.convert(self.root, project.MANIFEST, keep_checks=True)
        self.assertNotIn("original_checks", kept)
        self.assertNotIn("original_checks", report)
        bare = copy.deepcopy(self.graph)
        del bare["original_checks"]
        without = capabilities.plan_capabilities(self.root, bare, excluded=[])
        self.assertNotIn("original_checks", without["manifest"])
        self.assertEqual({key: value for key, value in plan.items() if key not in {"manifest", "manifest_sha256"}},
                         {key: value for key, value in without.items() if key not in {"manifest", "manifest_sha256"}})

    def test_a_record_that_is_not_what_the_contract_says_is_refused(self):
        def planned(change):
            graph = copy.deepcopy(self.graph)
            change(graph["original_checks"])
            return capabilities.plan_capabilities(self.root, graph, excluded=[])

        def refused(change):
            with self.assertRaises(ValueError) as raised:
                planned(change)
            return str(raised.exception)
        self.assertIn("left_out", refused(lambda record: record[0].update(left_out="because")))
        self.assertIn("repeats a check name", refused(lambda record: record[0].update(
            name="core tests", check={**record[0]["check"], "name": "core tests"})))
        self.assertIn("named as its check", refused(lambda record: record[0].update(name="other")))
        self.assertIn("unknown capability", refused(lambda record: record[0]["check"].update(capabilities=["nowhere"])))
        self.assertIn("unique id", refused(lambda record: record[0]["tests"].append(dict(record[0]["tests"][0]))))
        self.assertIn("disposition", refused(lambda record: record[0]["tests"][0].update(disposition="lost")))
        self.assertIn("beside its disposition", refused(lambda record: record[0]["tests"][0].update(reason="why")))
        self.assertIn("names a check of the manifest", refused(lambda record: record[0]["tests"][0].update(
            disposition="recovered", check="no such check")))
        self.assertIn("capabilities of the manifest", refused(lambda record: record[0]["tests"][0].update(
            disposition="migrate", capabilities=["nowhere"])))
        self.assertIn("Unsupported original_checks fields", refused(lambda record: record[0].update(note="x")))
        # What a converter that decides by test function adds is taken.
        plan = planned(lambda record: (record[0].update(left_out="split"), record[0]["tests"][1].update(
            disposition="recovered", check="core tests", names=["pkg.limit"], capabilities=["util"])))
        self.assertEqual(plan["manifest"]["original_checks"][0]["tests"][1], {
            "id": "tests/test_util.py::test_limit", "coupled": False, "disposition": "recovered", "check": "core tests",
            "names": ["pkg.limit"], "capabilities": ["util"]})


class OutcomeTests(unittest.TestCase):
    RECORD = [{"name": "tests-a", "check": {"name": "tests-a", "capabilities": ["core", "cli"]}, "files": ["tests/a.py"],
               "left_out": "private_structure", "names": ["p._x"], "tests": [
                   {"id": "tests/a.py::test_one", "coupled": False}, {"id": "tests/a.py::test_two", "coupled": True}]},
              {"name": "tests-b", "check": {"name": "tests-b", "capabilities": ["cli"]}, "files": ["tests/b.py"],
               "left_out": "split", "names": [], "tests": [
                   {"id": "tests/b.py::test_kept", "coupled": False, "disposition": "recovered", "check": "recovered-b"},
                   {"id": "tests/b.py::test_moved", "coupled": True, "disposition": "migrate", "reason": "replaces p._x"},
                   {"id": "tests/b.py::test_inner", "coupled": True, "disposition": "internal", "reason": "a cache"},
                   {"id": "tests/b.py::test_empty", "coupled": False, "disposition": "not_behavior"}]}]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-original-")
        self.addCleanup(temporary.cleanup)
        self.job = Path(temporary.name)
        self.plan = {"manifest": {"original_checks": copy.deepcopy(self.RECORD)}}

    def test_a_job_starts_with_every_test_unverified_but_those_a_converter_kept_or_set_aside(self):
        record = original_checks.outcome(self.RECORD)
        first, second = record["checks"]
        self.assertEqual((first["alias"], first["capabilities"], second["alias"]),
                         ("original-check-1", ["core", "cli"], "original-check-2"))
        self.assertEqual({key: value["state"] for key, value in second["tests"].items()}, {
            "tests/b.py::test_kept": "kept", "tests/b.py::test_moved": "unverified",
            "tests/b.py::test_inner": "excluded", "tests/b.py::test_empty": "excluded"})
        self.assertEqual(second["tests"]["tests/b.py::test_kept"], {"state": "kept", "public": True, "by": "recovered-b"})
        self.assertEqual(second["tests"]["tests/b.py::test_inner"]["reason"], "a cache")
        # A test that is no behaviour test is counted on neither side of public.
        self.assertIsNone(second["tests"]["tests/b.py::test_empty"]["public"])
        self.assertEqual(record["summary"], {"checks": 2, "tests": 6, "public": 2, "kept": 1, "migrated": 0,
                                             "excluded": 2, "unverified": 3, "public_unverified": 1})

    def test_a_recovered_test_is_a_criterion_only_where_its_check_is_in_the_selection(self):
        # One left-out check can come back as checks of several capabilities. With a selection that
        # leaves one of them out, nothing runs its tests, and the record said kept all the same.
        def state(scope):
            record = original_checks.outcome(self.RECORD, scope=scope)
            return record["checks"][1]["tests"]["tests/b.py::test_kept"]
        self.assertEqual(state({"retained": [{"name": "recovered-b"}], "retired": [], "needs_adaptation": []}),
                         {"state": "kept", "public": True, "by": "recovered-b"})
        self.assertEqual(state({"retained": [], "retired": [{"name": "recovered-b"}], "needs_adaptation": []}),
                         {"state": "excluded", "public": True, "reason": original_checks.OUTSIDE})
        self.assertEqual(state({"retained": [], "retired": [], "needs_adaptation": [{"name": "recovered-b"}]}),
                         {"state": "unverified", "public": True})
        # A plan's own classification is what a job loads its record with.
        plan = {"manifest": {"original_checks": copy.deepcopy(self.RECORD)}, "selection": {"kept": ["core", "cli"]},
                "checks": {"retained": [], "retired": [{"name": "recovered-b"}], "needs_adaptation": []}}
        loaded = original_checks.load(self.job, plan)
        self.assertEqual((loaded["checks"][1]["tests"]["tests/b.py::test_kept"]["state"], loaded["summary"]["kept"]),
                         ("excluded", 0))

    def test_a_reader_takes_a_tests_disposition_before_the_static_reading(self):
        self.assertIs(original_checks.public({"id": "t::a", "coupled": True, "disposition": "recovered"}), True)
        self.assertIs(original_checks.public({"id": "t::a", "coupled": False, "disposition": "migrate"}), False)
        self.assertIs(original_checks.public({"id": "t::a", "coupled": False}), True)

    def test_the_step_that_migrates_a_test_settles_its_state_and_the_totals_follow(self):
        self.assertIsNone(original_checks.load(self.job, {"manifest": {}}))  # no record: nothing to load or save
        self.assertFalse((self.job / original_checks.FILE).exists())
        # The designed check and the recovered one, as the plan holds them.
        self.plan["manifest"]["checks"] = [{"name": "contract-cli-3"}, {"name": "recovered-b"}]
        record = original_checks.settle(self.job, self.plan, "tests/b.py::test_moved", "migrated", by="contract-cli-3")
        self.assertEqual(record["checks"][1]["tests"]["tests/b.py::test_moved"],
                         {"state": "migrated", "public": False, "by": "contract-cli-3"})
        self.assertEqual((record["summary"]["migrated"], record["summary"]["unverified"]), (1, 2))
        original_checks.settle(self.job, self.plan, "tests/a.py::test_two", "excluded", reason="reads a private counter")
        saved = original_checks.load(self.job, self.plan)
        self.assertEqual(saved["summary"]["unverified"], 1)
        self.assertEqual(json.loads((self.job / original_checks.FILE).read_text()), saved)
        self.assertEqual((self.job / original_checks.FILE).stat().st_mode & 0o777, 0o600)
        for arguments, said in ((("tests/a.py::test_one", "migrated"), "names the check"),
                                (("tests/a.py::test_one", "excluded"), "says why"),
                                (("tests/a.py::test_one", "gone"), "state must be one of"),
                                (("tests/c.py::test_none", "unverified"), "No left-out original check has this test")):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError) as raised:
                original_checks.settle(self.job, self.plan, *arguments)
            self.assertIn(said, str(raised.exception))
        # A record saved for another plan is not this plan's: the plan's own is the record.
        other = {"manifest": {"original_checks": copy.deepcopy(self.RECORD[:1])}}
        self.assertEqual(original_checks.load(self.job, other)["summary"]["unverified"], 2)

    SHARED = [{"name": "suite", "check": {"name": "suite", "capabilities": ["core", "meter"]},
               "files": ["tests/a.py", "tests/m.py"], "left_out": "split", "names": [], "tests": [
                   {"id": "tests/a.py::test_one", "coupled": False, "disposition": "recovered", "check": "recovered-a"},
                   {"id": "tests/m.py::test_rate", "coupled": True, "disposition": "migrate", "reason": "reads m._last"},
                   {"id": "tests/m.py::test_unit", "coupled": True, "disposition": "migrate", "reason": "reads m._unit"}]},
              {"name": "meter", "check": {"name": "meter", "capabilities": ["meter"]}, "files": ["tests/m.py"],
               "left_out": "split", "names": [], "tests": [
                   {"id": "tests/m.py::test_rate", "coupled": True, "disposition": "migrate", "reason": "reads m._last"},
                   {"id": "tests/m.py::test_unit", "coupled": True, "disposition": "migrate", "reason": "reads m._unit"}]}]

    def test_a_test_function_that_two_checks_name_is_one_test(self):
        # A check of the whole suite and one of a single file of it were both left out: ten functions
        # were counted as nineteen, and a test the design migrated stayed unverified under the second
        # check, so the gap could never close.
        plan = {"manifest": {"original_checks": copy.deepcopy(self.SHARED),
                             "checks": [{"name": "recovered-a"}, {"name": "contract-meter-1"}]}}
        record = original_checks.load(self.job, plan)
        self.assertEqual(record["summary"], {"checks": 2, "tests": 3, "public": 1, "kept": 1, "migrated": 0,
                                             "excluded": 0, "unverified": 2, "public_unverified": 0})
        shown = original_checks.view(record)
        # Each check holds what it holds; the totals and a capability's counts take a test once.
        self.assertEqual([item["tests"] for item in shown["checks"]], [3, 2])
        self.assertEqual({name: (counts["tests"], counts["unverified"]) for name, counts in shown["capabilities"].items()},
                         {"core": (3, 2), "meter": (3, 2)})
        # One call settles the test under every check that names it.
        rate, unit = "tests/m.py::test_rate", "tests/m.py::test_unit"
        record = original_checks.settle(self.job, plan, rate, "migrated", by="contract-meter-1")
        self.assertEqual([check["tests"][rate] for check in record["checks"]],
                         [{"state": "migrated", "public": False, "by": "contract-meter-1"}] * 2)
        self.assertEqual((record["summary"]["migrated"], record["summary"]["unverified"]), (1, 1))
        record = original_checks.settle(self.job, plan, unit, "excluded", reason="Reads a private unit table.")
        self.assertEqual((record["summary"]["excluded"], record["summary"]["unverified"]), (1, 0))  # the gap closes
        self.assertEqual(original_checks.states(original_checks.load(self.job, plan)),
                         {"tests/a.py::test_one": "kept", rate: "migrated", unit: "excluded"})
        # A record in which two checks disagree about a test (nothing here writes one): the state that says less.
        record["checks"][1]["tests"][rate] = {"state": "unverified", "public": False}
        self.assertEqual(original_checks.distinct(record)[rate], {"state": "unverified", "public": False})
        self.assertEqual(original_checks.summary(record)["unverified"], 1)

    def test_a_test_is_migrated_only_while_the_check_that_stands_for_it_is_a_check_of_the_plan(self):
        # A design settles its tests and is stopped before its files join the plan; it cannot run again.
        # The record said migrated by a check that nothing runs, and the gap stayed closed.
        moved = "tests/b.py::test_moved"
        self.plan["manifest"]["checks"] = [{"name": "recovered-b"}]
        original_checks.settle(self.job, self.plan, moved, "migrated", by="contract-cli-3")
        written = (self.job / original_checks.FILE).read_text()
        stored, read = original_checks.stored(self.job, self.plan), original_checks.load(self.job, self.plan)
        self.assertEqual((stored["checks"][1]["tests"][moved]["state"], stored["summary"]["unverified"]), ("migrated", 2))
        self.assertEqual((read["checks"][1]["tests"][moved], read["summary"]["unverified"], read["summary"]["migrated"]),
                         ({"state": "unverified", "public": False}, 3, 0))
        self.assertEqual((self.job / original_checks.FILE).read_text(), written)  # reading rewrites nothing
        # Once the plan holds the check, the test is migrated for every reader.
        self.plan["manifest"]["checks"] = [{"name": "contract-cli-3"}, {"name": "recovered-b"}]
        self.assertEqual(original_checks.load(self.job, self.plan), stored)
        # The same of a test that a recovered check runs: a plan without that check has no criterion in it.
        self.plan["manifest"]["checks"] = [{"name": "contract-cli-3"}]
        kept = original_checks.load(self.job, self.plan)
        self.assertEqual((kept["checks"][1]["tests"]["tests/b.py::test_kept"], kept["summary"]["kept"]),
                         ({"state": "unverified", "public": True}, 0))

    def test_a_review_is_told_what_the_conversion_decided_for_each_test_function_once(self):
        # The review page said "3 test functions left out, 2 using only the public interface ... delivered
        # with gaps" of a check whose two public tests were recovered: they are criteria again, the job's
        # record has nothing unverified, and no gap comes of it.
        shown = original_checks.review(self.RECORD)
        self.assertEqual(shown["tests"], ["left_public", "left_coupled", "criterion", "migrate", "set_aside", "set_aside"])
        self.assertEqual([(item["check"], item["left_out"], item["functions"]) for item in shown["checks"]],
                         [("original-check-1", "private_structure", [0, 1]), ("original-check-2", "split", [2, 3, 4, 5])])
        # A test that two checks name has one number, so a page counts it once under any selection.
        shared = original_checks.review(self.SHARED)
        self.assertEqual(shared, {"tests": ["criterion", "migrate", "migrate"], "runs": [None, None, None], "runners": [], "checks": [
            {"check": "original-check-1", "capabilities": ["core", "meter"], "left_out": "split", "tests": 3,
             "functions": [0, 1, 2]},
            {"check": "original-check-2", "capabilities": ["meter"], "left_out": "split", "tests": 2, "functions": [1, 2]}]})
        text = json.dumps(shown) + json.dumps(shared)
        self.assertFalse(any(word in text for word in ("tests-a", "suite", "test_one", "tests/m.py", "m._last", "recovered-a")))
        # A test that is a criterion again is one while the check that runs it is in the selection. The page
        # counted four criteria where the record of the job had three: it is told which capabilities each
        # such check declares, and whether it leaves (a recovered check) or needs adaptation with them.
        nodes = ["tests/test_nanolize_recovered_b.py::test_kept"]
        scoped = original_checks.review(self.RECORD, [
            {"name": "other", "capabilities": ["core"]},
            {"name": "recovered-b", "capabilities": ["cli", "core"], "role": "contract", "test_nodes": nodes}])
        self.assertEqual((scoped["runs"], scoped["runners"]),
                         ([None, None, 0, None, None, None], [{"capabilities": ["cli", "core"], "recovered": True}]))
        self.assertEqual(original_checks.review(self.SHARED, [{"name": "recovered-a", "capabilities": ["core"]}])["runners"],
                         [{"capabilities": ["core"], "recovered": False}])
        self.assertEqual((shown["runs"], shown["runners"]), ([None] * 6, []))  # the checks were not given
        # A published plan that is read back keeps the view, checked; one from before has counts only.
        self.assertEqual(original_checks.published(shared["checks"], shared["tests"], shared["runs"], shared["runners"]), shared)
        self.assertEqual(original_checks.published(scoped["checks"], scoped["tests"], scoped["runs"], scoped["runners"]), scoped)
        old = [{"check": "original-check-1", "capabilities": ["core"], "left_out": "private_structure", "tests": 3, "public": 2}]
        self.assertEqual(original_checks.published(old, []), {"tests": [], "checks": [
            {"check": "original-check-1", "capabilities": ["core"], "left_out": "private_structure", "tests": 3}]})
        for runs, runners in (([None, None, 3, None, None, None], scoped["runners"]), ([None], scoped["runners"]),
                              (scoped["runs"], [{"capabilities": "cli", "recovered": True}]),
                              (scoped["runs"], [{"capabilities": ["cli"], "recovered": "yes"}])):
            with self.subTest(runs=runs, runners=runners), self.assertRaises(ValueError):
                original_checks.published(scoped["checks"], scoped["tests"], runs, runners)
        for checks, kinds in (([{**shared["checks"][0], "functions": [0, 1, 7]}], shared["tests"]),
                              ([{**shared["checks"][0], "check": "suite"}], shared["tests"]),
                              ([{**shared["checks"][0], "left_out": "lost"}], shared["tests"]),
                              (shared["checks"], ["criterion", "migrate", "verified"]), ("checks", [])):
            with self.subTest(checks=checks, kinds=kinds), self.assertRaises(ValueError):
                original_checks.published(checks, kinds)

    def test_what_a_report_shows_names_no_check_and_no_test(self):
        shown = original_checks.view(original_checks.outcome(self.RECORD))
        self.assertEqual([item["check"] for item in shown["checks"]], ["original-check-1", "original-check-2"])
        # A check of two capabilities counts under both; the numbers of two capabilities are not a total.
        self.assertEqual({name: (counts["tests"], counts["unverified"]) for name, counts in shown["capabilities"].items()},
                         {"cli": (6, 3), "core": (2, 2)})
        text = json.dumps(shown)
        self.assertFalse(any(word in text for word in ("tests-a", "tests-b", "test_one", "tests/a.py", "p._x")))


class ContractTests(contract_fixture.ContractFixture):
    """A controller's contract that selects fewer checks than the job's requirements hold."""

    def test_a_contract_that_leaves_a_recovered_check_out_is_planned_and_its_tests_are_no_criteria_there(self):
        # The record named the recovered check, the contract's manifest no longer held it, and the planner
        # refused the manifest: the controller was told that the requirements no longer plan on their source.
        file = "tests/test_export.py"
        self.manifest["original_checks"] = [{
            "name": "export tests", "files": [file], "left_out": "split", "names": ["extra._cache"],
            "check": {"name": "export tests", "capabilities": ["extra"], "argv": [sys.executable, "-m", "pytest", file]},
            "tests": [{"id": file + "::test_writes", "coupled": False, "disposition": "recovered", "check": "export-check"},
                      {"id": file + "::test_cache", "coupled": True, "disposition": "internal", "reason": "a cache"}]}]
        config, plan = self.start()
        whole = original_checks.load(self.job, plan)
        self.assertEqual((whole["summary"]["kept"], whole["summary"]["unverified"]), (1, 0))
        _, subset = contract.save_contract(config, self.root, plan, "Diagnose the core", check_names=["check-1"])
        self.assertEqual([check["name"] for check in subset["manifest"]["checks"]], ["core-contract"])
        # Under that contract the recovered test is a test that left with its check; the other is as it was.
        (entry,) = subset["manifest"]["original_checks"]
        self.assertEqual(entry["tests"][0], {"id": file + "::test_writes", "coupled": False})
        self.assertEqual(entry["tests"][1], plan["manifest"]["original_checks"][0]["tests"][1])
        under = original_checks.load(self.job, subset)
        self.assertEqual((under["summary"]["kept"], under["summary"]["unverified"], under["summary"]["public_unverified"],
                          under["summary"]["excluded"]), (0, 1, 1, 1))
        # A record the job saved under its requirements reads the same way under the contract, and is not rewritten.
        original_checks.save(self.job, whole)
        self.assertEqual(original_checks.load(self.job, subset)["summary"]["unverified"], 1)
        self.assertEqual(original_checks.load(self.job, plan), original_checks.stored(self.job, plan))
        self.assertEqual(original_checks.load(self.job, plan)["summary"]["unverified"], 0)
        # The requirements are what they were: acceptance is judged against them, whatever a contract selects.
        self.assertEqual(plan["manifest"]["original_checks"][0]["tests"][0]["check"], "export-check")
        # A contract that keeps the recovered check, and the complete one, carry the record unchanged.
        _, other = contract.save_contract(config, self.root, plan, "Diagnose the export", check_names=["check-2"])
        self.assertEqual(other["manifest"]["original_checks"], plan["manifest"]["original_checks"])
        _, restored = contract.save_contract(config, self.root, plan, "Restore")
        self.assertEqual(restored, plan)


class JobTests(unittest.TestCase):
    """A job whose plan carries the record: the status it ends with and what its result says."""
    for _name in ("setUp", "git", "write_runner", "controller", "selection", "wait", "private", "assert_original_unchanged"):
        locals()[_name] = getattr(execution_fixture.ExecutionTests, _name)

    LEFT = [{"name": "structure tests", "check": {"name": "structure tests", "capabilities": ["core"],
                                                 "argv": [sys.executable, "tests/test_structure.py"]},
             "files": ["tests/test_structure.py"], "left_out": "private_structure", "names": ["core._cache"], "tests": [
                 {"id": "tests/test_structure.py::test_reads", "coupled": False},
                 {"id": "tests/test_structure.py::test_defaults", "coupled": False},
                 {"id": "tests/test_structure.py::test_cache", "coupled": True}]}]

    def deliver(self, key):
        from test_execution_installation import ExecutionInstallationTests
        controller = self.controller(installation_checks=ExecutionInstallationTests.installation_checks(self))
        return self.wait(controller, controller.submit(self.selection(controller), key), timeout=120)

    def test_a_job_whose_conversion_left_checks_out_ends_with_gaps_and_says_how_many(self):
        self.assertEqual(self.deliver("whole")["status"], "succeeded")  # the job as it is without the record
        self.manifest["original_checks"] = copy.deepcopy(self.LEFT)
        result = self.deliver("left-out")
        # Every check and the installation passed, and three test functions were judged by nothing.
        self.assertEqual((result["status"], result["result"]["verification_status"],
                          result["result"]["installation"]["status"]), ("completed_with_gaps", "checks_passed", "passed"))
        self.assertEqual(result["result"]["summary"],
                         "Delivered with gaps (original checks not verified: 3 test functions of 1 original checks left "
                         "acceptance at conversion, 2 of them use only the public interface); no full preservation "
                         "claim is made.")
        shown = result["result"]["original_checks"]
        self.assertEqual(shown["summary"], {"checks": 1, "tests": 3, "public": 2, "kept": 0, "migrated": 0,
                                            "excluded": 0, "unverified": 3, "public_unverified": 2})
        self.assertEqual((shown["checks"][0]["check"], shown["checks"][0]["capabilities"], sorted(shown["capabilities"])),
                         ("original-check-1", ["core"], ["core"]))
        # The job keeps the names for its owner; what others read of the job has none.
        saved = json.loads(self.private(result, original_checks.FILE).read_text())
        self.assertEqual(saved["checks"][0]["tests"]["tests/test_structure.py::test_cache"],
                         {"state": "unverified", "public": False})
        self.assertFalse(any(word in json.dumps(result) for word in ("structure tests", "test_reads", "core._cache")))
        # The report says it where the capability is read: what stayed in acceptance, and what left it.
        site = json.loads(self.private(result, "report-site.json").read_text())
        data = json.loads((Path(site["site_dir"]) / "data.json").read_text())
        core = next(node for node in data["nodes"] if node["id"] == "core")
        self.assertEqual({key: core["original_checks"][key] for key in ("tests", "public", "unverified", "retained_checks")},
                         {"tests": 3, "public": 2, "unverified": 3, "retained_checks": 1})
        self.assertIn("3 test functions of original checks left acceptance at conversion and nothing verified them "
                      "(2 use only the public interface)", core["validation"]["blockers"])
        self.assertEqual(data["summary"]["original_checks"]["unverified"], 3)
        self.assertNotIn("original_checks", next(node for node in data["nodes"] if node["id"] == "app"))
        self.assertFalse(any(word in json.dumps(data) for word in ("structure tests", "test_reads", "core._cache")))
        self.assert_original_unchanged()

    def test_the_summary_names_the_left_out_tests_also_when_another_gap_chose_its_sentence(self):
        # Without an installation check (the default) the job has a second gap, and its summary spoke of
        # "verification gaps" alone: the owner, who reads the summary on the run page, never read of the
        # tests that nothing verified. A controller job names every gap.
        self.manifest["original_checks"] = copy.deepcopy(self.LEFT)
        controller = self.controller()
        result = self.wait(controller, controller.submit(self.selection(controller), "two-gaps"), timeout=120)
        self.assertEqual((result["status"], result["result"]["installation"]["status"]),
                         ("completed_with_gaps", "not_configured"))
        self.assertEqual(result["result"]["summary"],
                         "Candidate artifacts are available with verification gaps; no full preservation claim is made. "
                         "One of the gaps: 3 test functions of 1 original checks that left acceptance at conversion were "
                         "verified by nothing (2 of them use only the public interface).")
        # The same job without the record says what it said.
        del self.manifest["original_checks"]
        controller = self.controller()
        plain = self.wait(controller, controller.submit(self.selection(controller), "one-gap"), timeout=120)
        self.assertEqual(plain["result"]["summary"],
                         "Candidate artifacts are available with verification gaps; no full preservation claim is made.")


if __name__ == "__main__":
    unittest.main()
