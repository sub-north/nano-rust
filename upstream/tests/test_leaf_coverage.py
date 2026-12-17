# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Leaf coverage from knockout outcomes: valid leaves, why the others lack a valid test, and what is only marked."""

from __future__ import annotations

import unittest

from nanolize.leaf_coverage import awaiting_knockout, leaf_coverage
from nanolize.leaf_test_validity import validate_policy


def coverage(matrix):
    """Strict coverage of leaves a, b and c by checks that pass and repeat, with these knockout outcomes."""
    plan = {"selection": {"kept": ["a", "b", "c"]},
            "capabilities": [{"id": leaf, "parent": None, "files": [leaf + ".py"]} for leaf in "abc"],
            "checks": {"retained": [{"name": name, "capabilities": list(pairs)} for name, pairs in matrix.items()]}}
    checks = {name: {"baseline_passed": True, "stability": "stable"} for name in matrix}
    return leaf_coverage(plan, {"policy": validate_policy({"strict": True}), "checks": checks, "matrix": matrix})


class LeafCoverageTests(unittest.TestCase):
    def test_a_test_awaiting_its_knockout_is_reported_apart_and_still_uncovered(self):
        result = coverage({
            "a-slow": {"a": {"outcome": "not_assessed", "reason": "knockout_budget_exhausted"}},
            "a-weak": {"a": {"outcome": "survived"}},
            "b-heavy": {"b": {"outcome": "not_assessed", "reason": "heavy_check"}},
            "c-flaky": {"c": {"outcome": "unconfirmed_kill", "reason": "kill_not_reproduced"}},
        })
        # Only a's slow test may still prove valid; a heavy check or a kill that did not reproduce never will.
        # No knockout ran on the heavy one, which is said as such: it is no test that survived its knockout.
        self.assertEqual(result["why_missing"], {"a": ["knockout_not_assessed"], "b": ["knockout_not_run"],
                                                 "c": ["no_behavioral_knockout_failure"]})
        self.assertEqual(awaiting_knockout(result["why_missing"]), ["a"])  # the only leaf design leaves alone
        self.assertEqual((result["status"], result["valid"], result["missing"]), ("blocked", [], ["a", "b", "c"]))

    def test_a_leaf_whose_knockout_breaks_importing_is_a_gap_of_its_own(self):
        broken = {"outcome": "not_assessable", "reason": "knockout_breaks_import"}
        result = coverage({"a-any": {"a": broken},
                           "b-top": {"b": {"outcome": "killed", "kill_kind": "import"}, "c": broken},
                           "b-weak": {"b": {"outcome": "survived"}}})
        # Never valid without evidence, as a leaf with nothing to knock out is: the project needs it to import.
        self.assertEqual((result["valid"], result["missing"]), ([], ["a", "b", "c"]))
        self.assertEqual(result["why_missing"], {
            "a": ["knockout_breaks_import"], "c": ["knockout_breaks_import"],
            "b": ["import_only_knockout_failure", "no_behavioral_knockout_failure"]})  # b's tests can be improved
        # It says how these checks use the leaf, not what a designed test would show: design is asked for it.
        self.assertEqual(awaiting_knockout(result["why_missing"]), [])
        self.assertEqual([(item["code"], item["capabilities"]) for item in result["issues"] + result["warnings"]],
                         [("selected_leaf_valid_checks_missing", ["a", "b", "c"]),
                          ("selected_leaf_knockout_breaks_import", ["a", "c"])])

    def test_a_leaf_valid_without_its_own_knockout_is_a_warning_only(self):
        result = coverage({
            "a-shared": {"a": {"outcome": "not_assessable", "reason": "no_exclusive_python_source"}},
            "b-killed": {"b": {"outcome": "killed", "kill_kind": "behavior"}},
        })
        self.assertEqual((result["status"], result["valid"], result["missing"]), ("blocked", ["a", "b"], ["c"]))
        self.assertEqual([item["code"] for item in result["issues"]], ["selected_leaf_valid_checks_missing"])
        self.assertEqual([(item["code"], item["capabilities"]) for item in result["warnings"]],
                         [("selected_leaf_knockout_not_assessable", ["a"])])
        self.assertEqual(coverage({"a-shared": {"a": {"outcome": "not_assessable", "reason": "no_function_bodies"}},
                                   "b-killed": {"b": {"outcome": "killed", "kill_kind": "behavior"}},
                                   "c-killed": {"c": {"outcome": "killed", "kill_kind": "behavior"}}})["status"], "ready")


if __name__ == "__main__":
    unittest.main()
