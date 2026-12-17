# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The test design of a job that has performance acceptance on and may design more than once.

main writes a job's performance files and its performance contract in the one design a job has;
the branch lets a controller job design several times before its seal, and for named leaves. The
merge keeps both (execution._freeze_designed_tests): the job's first design call writes the
performance files, for every leaf that can have a criterion whatever leaves the call names, and
the contract; a later call writes none and leaves the contract as it is. And when the baseline
with a design's accepted files cannot be kept (the capture that follows the design drops it:
execution._drop_designs), the performance files of that commit go too, and the contract is
written again without them.

The designers are stand-ins (leaf_test_design.design_tests is replaced): what is under test is
what the job asks them, keeps and freezes.
"""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from nanolize import baseline_guard, execution, performance
from nanolize.leaf_test_validity import validate_policy

COUNT = "tests/nanolize_contracts/core/count_reads.py"


class DesignCallsWithPerformanceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        nodes = [{"id": "app", "parent": None, "files": []}, {"id": "core", "parent": "app", "files": ["core.py"]},
                 {"id": "extra", "parent": "app", "files": ["extra.py"]}]
        self.plan = {"git_head": "0" * 40, "capabilities": nodes, "selection": {"kept": ["app", "core", "extra"]},
                     "checks": {"retained": [{"name": "suite"}]},
                     "manifest": {"knowledge": {}, "checks": [{"name": "suite", "capabilities": ["extra"],
                                                               "argv": ["pytest", "tests"]}]}}
        policy = validate_policy({"test_template": {
            "argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}})
        self.config = {"check_validation": policy, "runner_argv": ["codex"], "job_id": "a" * 32,
                       "created_epoch": time.time(), "job_timeout": 36000,
                       # Scope "leaves": every selected leaf that can have a criterion is measured (the scope
                       # "declared" has tests of its own, test_performance_declared).
                       "performance": performance.normalize({"scope": "leaves"})}
        # core has no valid test, extra has its own: a design for tests alone would give extra no designer.
        self.baseline = {"leaf_coverage": {"missing": ["core"], "valid": ["extra"], "exempted": [], "why_missing": {}}}
        self.asked = []

    def designers(self, files=(), tests=()):
        """design_tests' stand-in: it accepts ``tests``, and for a call that is asked for performance files it
        hands back ``files`` as the accepted ones (what the real one writes into ``measured``)."""
        def design(tree, base, plan, targets, policy, template, directory, identity, designer, reviewer=None, **asked):
            self.asked.append({"targets": list(targets), "directory": Path(directory).name,
                               **{key: asked.get(key) for key in ("covered", "performance", "measure")}})
            if asked.get("measured") is not None:
                asked["measured"].update(files=list(files), declined={}, seconds=1.5, place="local",
                                         leaves={leaf: "no_accepted_file" for leaf in asked["measure"]
                                                 if leaf not in {item["capability"] for item in files}})
            return list(tests), [], [], None
        return design

    def design(self, files=(), tests=(), **more):
        """One design call of the job: the plan it returns (the designed one when it committed files) and what
        it told its caller. A call that committed is kept on record for the capture that follows, as the tool does."""
        call = {}
        with patch.object(execution, "_event") as said, patch("nanolize.leaf_test_design._private_repository"), \
                patch("nanolize.leaf_test_validity._lend_built"), \
                patch("nanolize.leaf_test_design.performance_targets", return_value=(["core", "extra"], {})), \
                patch("nanolize.leaf_test_design.design_tests", side_effect=self.designers(files, tests)), \
                patch("nanolize.leaf_test_design.commit_tests") as committed, \
                patch("nanolize.leaf_test_design._with_tests", side_effect=lambda manifest, tests, tree: manifest), \
                patch.object(execution, "_replan",
                             side_effect=lambda config, tree, manifest, like=None: {**self.plan, "git_head": "1" * 40}):
            result = execution._freeze_designed_tests(self.config, self.plan, self.baseline, self.base, self.base,
                                                      call=call, **more)
        if result is not self.plan:
            execution._pend_design(self.base, self.plan, call["committed"])
        self.events = [item.args[2] for item in said.call_args_list]
        self.committed = committed
        return result, call

    def drop(self):
        """What the capture after a design does when the original changed under it: the plan the job is back on
        and what was dropped."""
        changed = baseline_guard.OriginalChanged("The original's inputs or environment changed during its baseline capture")
        with patch.object(execution, "_event") as said, patch.object(execution, "_rewind_original") as rewound:
            result = execution._drop_designs(self.config, self.base, self.base, changed)
        self.events = [item.args[2] for item in said.call_args_list]
        self.rewound = rewound
        return result

    def contract(self):
        return performance.contract(self.base)

    def record(self):
        return json.loads((self.base / "designed-tests.json").read_text())

    def test_the_first_design_call_writes_the_performance_files_for_every_leaf_and_a_later_one_writes_none(self):
        # A controller's first call names one leaf. The owner's performance files are no target it chooses.
        plan, call = self.design(leaves=["core"])
        self.assertIs(plan, self.plan)  # nothing was accepted
        (first,) = self.asked
        self.assertEqual((first["targets"], first["measure"], first["performance"]),
                         (["core", "extra"], ["core", "extra"], self.config["performance"]))
        self.assertEqual(first["covered"], ["extra"])  # extra has its valid tests: a session for performance files alone
        contract = self.contract()
        self.assertEqual((contract["files"], contract["original_git_head"]), ([], self.plan["git_head"]))
        self.assertEqual({leaf: item["reason"] for leaf, item in contract["leaves"].items()},
                         {"core": "no_accepted_file", "extra": "no_accepted_file"})
        self.assertIn(" Performance files are designed for 2 selected leaves.", " ".join(self.events))
        # The call's record names the leaves it gave a designer for tests: extra is none of them, so a later call
        # may still give extra its scenario files, and the leaf it was named is not reported as given no designer.
        self.assertEqual((call["record"]["leaves"], self.record()["leaves"]), (["core"], ["core"]))
        self.assertNotIn("not_targeted", call)
        self.assertEqual(self.record()["performance"], [])
        written = (self.base / performance.CONTRACT).read_bytes()

        # A later call of the same job: what is still open is core's test. It is asked for no performance file, and
        # the contract stands as it was written (one contract numbers the criteria, and it is sealed once).
        plan, call = self.design()
        second = self.asked[1]
        self.assertEqual((second["targets"], second["measure"], second["performance"], second["directory"]),
                         (["core"], None, None, "call-2"))
        self.assertEqual((self.base / performance.CONTRACT).read_bytes(), written)
        self.assertNotIn("erformance", " ".join(self.events))
        both = self.record()
        self.assertEqual((len(both["calls"]), both["leaves"]), (2, ["core"]))
        self.assertEqual(both["performance"] if "performance" in both else [], [])

    def test_a_call_that_names_a_leaf_with_its_tests_gives_it_a_designer_for_performance_files_and_says_so(self):
        # extra has its valid tests and no original test to migrate: without performance acceptance the call gives
        # it no designer and says why (has_valid_test). Here it gets one, for performance files alone.
        _, call = self.design(leaves=["extra"])
        self.assertEqual(self.asked[0]["targets"], ["core", "extra"])
        self.assertNotIn("not_targeted", call)
        self.assertEqual(call["record"]["leaves"], [])  # no leaf was asked for a test, a scenario file or a migration
        self.assertEqual(self.events[0], "Designing performance files for 2 selected leaves.")  # and the event says so

    def test_performance_files_go_with_a_design_whose_baseline_cannot_be_kept(self):
        (self.base / COUNT).parent.mkdir(parents=True)
        (self.base / COUNT).write_text("def test_one_lookup():\n    assert True\n")
        files = [{"path": COUNT, "kind": "count", "capability": "core", "content": "def test_one_lookup():\n    assert True\n",
                  "check": {"name": "performance-core-1", "argv": [sys.executable, "-m", "pytest", COUNT], "compare": "exit"},
                  "cases": [{"function": "test_one_lookup", "measures": "One lookup for each read."}]}]
        designed, call = self.design(files)
        # The files are committed and the contract names them: the step ends there, and the capture is the next step.
        self.assertEqual(designed["git_head"], "1" * 40)
        self.assertEqual(([item["path"] for item in self.contract()["files"]], self.contract()["original_git_head"]),
                         ([COUNT], "1" * 40))
        self.committed.assert_called_once()
        self.assertEqual(call["committed"]["performance"]["files"], 1)
        self.assertIn("Committed 0 designed files and 1 performance files on the original. The original baseline is "
                      "captured again with them by the job's next step", " ".join(self.events))
        # The original changes under that capture. The design is dropped: the original is back at the commit the
        # job had before it, and so is what the job freezes.
        plan, dropped = self.drop()
        self.assertEqual((plan, dropped), (self.plan, {"tests": 0, "performance": 1}))
        self.rewound.assert_called_once_with(self.base, self.plan["git_head"])
        self.assertEqual(execution._pending_designs(self.base), [])
        contract = self.contract()
        # Before the merge decided it: the contract would have named a file and a commit the original no longer holds.
        self.assertEqual((contract["files"], contract["original_git_head"]), ([], self.plan["git_head"]))
        self.assertEqual({leaf: item.get("reason") for leaf, item in contract["leaves"].items()},
                         {"core": "no_accepted_file", "extra": "no_accepted_file"})
        record = self.record()
        self.assertNotIn("performance", record)
        self.assertEqual(record["performance_dropped"], 1)
        # The event says what was dropped. Before: "the 0 accepted designed tests could not be kept", for a design
        # that had accepted a performance file and no test (a review of the merge found it).
        (said,) = [text for text in self.events if "could not be kept" in text]
        self.assertTrue(said.startswith("The original's baseline with the 1 accepted performance files could not be kept"), said)
        self.assertIn("these leaves have no performance criterion", said)
        # A later call designs no performance file (the contract stands), and the record of both calls still says
        # at its top that the job lost one. Before: only the first call's own record said it.
        self.design()
        both = self.record()
        self.assertEqual((len(both["calls"]), both["performance_dropped"]), (2, 1))
        self.assertEqual(self.contract()["files"], [])

    def test_a_dropped_design_that_accepted_no_performance_file_has_its_contract_at_the_commit_the_job_is_back_on(self):
        # The contract is written at the commit that holds the accepted files. When that commit is dropped, a design
        # with a performance file wrote the contract again; one that accepted a test alone left it naming a commit
        # the original no longer holds (found by a review of the merge).
        test = {"path": "tests/nanolize_contracts/core/test_reads.py", "capability": "core",
                "check": {"name": "contract-core-aaaaaa-1"}}
        self.design(tests=[test])
        self.assertEqual(self.contract()["original_git_head"], "1" * 40)  # the contract names the commit with the test
        plan, dropped = self.drop()
        self.assertEqual((plan, dropped), (self.plan, {"tests": 1, "performance": 0}))
        contract = self.contract()
        self.assertEqual((contract["files"], contract["original_git_head"]), ([], self.plan["git_head"]))  # before: "1" * 40
        (said,) = [text for text in self.events if "could not be kept" in text]
        self.assertTrue(said.startswith("The original's baseline with the 1 accepted designed tests could not be kept"), said)
        self.assertNotIn("erformance", said)
        self.assertNotIn("performance_dropped", self.record())


if __name__ == "__main__":
    unittest.main()
