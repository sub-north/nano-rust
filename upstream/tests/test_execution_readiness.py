# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Submission readiness is scope-aware, always strict and never executes."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import capability_verification, rewrite, verification
from nanolize.capabilities import carried_paths, discover_capabilities, plan_capabilities
from nanolize import ecosystems
from nanolize.execution_readiness import (CERTAIN_FAILURES, ReadinessBlocked, audit_execution_readiness, check_notes,
                                          require_execution_readiness)
from nanolize.repository import collect_snapshot


class ExecutionReadinessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n")
        (self.root / "extra.py").write_text("VALUE = 1\n" + "# optional\n" * 50)
        (self.root / "tests").mkdir()
        (self.root / "tests/test_core.py").write_text(
            "from core import run\nprint(run(3))\n"
        )
        (self.root / "tests/test_extra.py").write_text("import extra\nprint(extra.VALUE)\n")
        (self.root / "tests/test_mixed.py").write_text(
            "from core import run\nimport extra\nprint(run(extra.VALUE))\n"
        )
        self.manifest = {
            "schema_version": 1, "name": "Readiness", "goal": "Keep computation",
            "capabilities": [
                {"id": "app", "label": "App", "required": True},
                {"id": "core", "label": "Core", "parent": "app", "required": True,
                 "paths": ["core.py"]},
                {"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"]},
            ],
            "checks": [self.check("core"), self.check("extra")],
        }

    def check(self, name, **changes):
        result = {
            "name": name, "argv": [sys.executable, "-B", f"tests/test_{name}.py"],
            "test_nodes": [f"tests/test_{name}.py"], "capabilities": [name],
            "compare": "output", "role": "contract",
        }
        result.update(changes)
        return result

    def plan(self, **changes):
        return plan_capabilities(self.root, self.manifest, **changes)

    def audit(self, **changes):
        return audit_execution_readiness(self.root, self.plan(**changes), True)

    def codes(self, result):
        return {issue["code"] for issue in result["issues"]}

    def seal_rule(self, plan):
        """What the seal of the contract says of ``plan``: rewrite.protected_files over the original, with
        every check of the manifest and what it reads, as the baseline the seal reads records them. Returns
        the test modules it froze by name; the rule's refusal is raised."""
        checks, frozen = capability_verification._all_checks(plan), []
        rewrite.protected_files(self.root, None, plan["inventory"], frozen, original={
            "snapshot": collect_snapshot(self.root), "checks": checks,
            "verification_inputs": verification._verification_inputs(self.root, checks)}, carried=carried_paths(plan))
        return frozen

    def script(self, capability="tooling", **changes):
        """A production script the plan maps, and an exit-status check whose command names it."""
        (self.root / "tools").mkdir()
        (self.root / "tools/run.sh").write_text("#!/bin/sh\necho hi\n")
        self.manifest["capabilities"].append({"id": "tooling", "label": "Tooling", "parent": "app", "required": True,
                                              "paths": ["tools/run.sh"]})
        self.manifest["checks"].append({"name": "script-syntax", "argv": ["sh", "-n", "tools/run.sh"],
                                        "capabilities": [capability], "compare": "exit", "role": "contract", **changes})

    def test_partial_selection_only_requires_selected_source_leaves(self):
        result = self.audit()
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["coverage"]["selected_source_leaves"], ["core"])
        self.assertEqual(result["coverage"]["leaf_checks"], {"core": ["core"]})
        self.assertEqual(result["coverage"]["retired_checks"], ["extra"])
        self.assertEqual(self.audit(excluded=[])["coverage"]["covered_source_leaves"],
                         ["core", "extra"])

    def test_missing_leaf_mapping_blocks_readiness(self):
        self.manifest["checks"] = []
        plan = self.plan()
        result = audit_execution_readiness(self.root, plan)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("selected_leaf_checks_missing", self.codes(result))
        self.assertIn("behavior_output_contract_missing", self.codes(result))
        with self.assertRaisesRegex(ValueError, "Execution readiness blocked:.*selected_leaf") as refusal:
            require_execution_readiness(self.root, plan)
        # The refusal names the blocked capabilities, so the review page can say what to deselect.
        self.assertEqual(refusal.exception.issues["selected_leaf_checks_missing"], {"core"})

    def test_parent_mapping_does_not_claim_descendant_coverage(self):
        self.manifest["checks"] = [self.check("core", capabilities=["app"])]
        result = self.audit()
        self.assertEqual(result["coverage"]["uncovered_source_leaves"], ["core"])
        self.assertEqual(result["coverage"]["output_contract_checks"], [])
        self.assertEqual(result["status"], "blocked")

    def test_exit_only_checks_are_not_behavior_fingerprints(self):
        self.manifest["checks"][0]["compare"] = "exit"
        result = self.audit()
        self.assertEqual(result["coverage"]["covered_source_leaves"], ["core"])
        self.assertEqual(self.codes(result), {"behavior_output_contract_missing"})
        # The retired output check must not make this ready.
        self.assertEqual(result["coverage"]["output_contract_checks"], [])

    def test_original_output_check_also_supplies_comparable_behavior(self):
        self.manifest["checks"][0]["role"] = "original"
        self.assertEqual(self.audit()["status"], "ready")

    def test_missing_retired_import_mapping_blocks_lazy_config_style_check(self):
        self.manifest["checks"][0]["test_nodes"] = ["tests/test_mixed.py"]
        result = self.audit()
        self.assertIn("check_scope_mapping_incomplete", self.codes(result))
        gap = next(i for i in result["issues"] if i["code"] == "check_scope_mapping_incomplete")
        self.assertEqual(gap["capabilities"], ["extra"])
        self.assertEqual(result["coverage"]["usable_checks"], [])

    def test_mixed_original_requires_explicit_adaptation_despite_other_coverage(self):
        self.manifest["checks"].append(self.check(
            "mixed", role="original", capabilities=["core", "extra"]
        ))
        result = self.audit()
        self.assertEqual(self.codes(result), {"mixed_check_needs_adaptation"})
        self.assertEqual(result["coverage"]["covered_source_leaves"], ["core"])

    def test_valid_frozen_adaptation_covers_mixed_retained_portion(self):
        self.manifest["checks"] = [
            self.check("mixed", role="original", capabilities=["core", "extra"]),
            self.check("core", role="adapted", adapts="mixed"),
        ]
        result = self.audit()
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["coverage"]["adaptations"], {"mixed": ["core"]})
        self.assertEqual(result["coverage"]["usable_checks"], ["core"])

    def test_adaptation_without_node_provenance_is_unusable(self):
        self.manifest["checks"] = [
            self.check("mixed", role="original", capabilities=["core", "extra"]),
            self.check("core", role="adapted", adapts="mixed", test_nodes=[]),
        ]
        result = self.audit()
        self.assertIn("check_scope_invalid", self.codes(result))
        self.assertIn("mixed_check_needs_adaptation", self.codes(result))

    def test_adaptation_cannot_claim_capabilities_absent_from_original(self):
        self.manifest["checks"] = [
            self.check("extra", role="original"),
            self.check("core", role="adapted", adapts="extra"),
        ]
        result = self.audit()
        self.assertIn("invalid_check_adaptation", self.codes(result))
        self.assertEqual(result["coverage"]["usable_checks"], [])

    def test_adaptation_cannot_cover_only_one_of_two_retained_parts(self):
        (self.root / "second.py").write_text("VALUE = 2\n")
        self.manifest["capabilities"].append({
            "id": "second", "label": "Second", "required": True,
            "parent": "app", "paths": ["second.py"],
        })
        self.manifest["checks"] = [
            self.check("mixed", role="original", capabilities=["core", "second", "extra"]),
            self.check("core", role="adapted", adapts="mixed"),
        ]
        result = self.audit()
        gap = next(i for i in result["issues"] if i["code"] == "mixed_check_needs_adaptation")
        self.assertEqual(gap["capabilities"], ["second"])

    def test_unusable_retired_test_does_not_poison_selected_scope(self):
        self.manifest["checks"][1]["test_nodes"] = ["tests/test_extra.py::missing"]
        self.assertEqual(self.audit()["status"], "ready")

    def test_missing_input_is_not_usable_coverage(self):
        self.manifest["checks"][0]["inputs"] = ["tests/missing.json"]
        result = self.audit()
        self.assertIn("check_inputs_unavailable", self.codes(result))
        self.assertEqual(result["coverage"]["covered_source_leaves"], [])

    def test_symlinked_input_is_not_followed(self):
        (self.root / "tests/alias.json").symlink_to(self.root / "core.py")
        self.manifest["checks"][0]["inputs"] = ["tests/alias.json"]
        self.assertIn("check_inputs_unavailable", self.codes(self.audit()))

    def test_a_check_that_freezes_production_source_is_flagged_before_the_seal_refuses_it(self):
        # A check that compares exit codes freezes every file of the repository its command names. The
        # script is production source the plan maps: the seal refused the contract for it, after the
        # baselines and the test design had run, and the audit had called the same plan ready.
        self.script()
        plan = self.plan()
        result = audit_execution_readiness(self.root, plan, True)
        self.assertEqual(result["status"], "blocked")
        issue = next(issue for issue in result["issues"] if issue["code"] == "check_freezes_production_source")
        self.assertEqual((issue["check"], issue["paths"]), ("script-syntax", ["tools/run.sh"]))
        self.assertIn("tools/run.sh", issue["detail"])
        self.assertEqual(result["coverage"]["usable_checks"], ["core"])
        self.assertEqual(result["coverage"]["uncovered_source_leaves"], ["tooling"])
        with self.assertRaisesRegex(ValueError, r"freeze production implementation as oracle input \(tools/run\.sh\)"):
            self.seal_rule(plan)
        with self.assertRaisesRegex(ValueError, "check_freezes_production_source"):
            require_execution_readiness(self.root, plan)
        # A baseline captured outside a job is sealed by nothing: there the file is a frozen input that
        # may not change, and the audit of such a capture leaves the check usable.
        plain = audit_execution_readiness(self.root, plan, True, job=False)
        self.assertEqual((plain["status"], plain["coverage"]["usable_checks"]), ("ready", ["core", "script-syntax"]))
        # With the script out of the command the same plan is ready, and the seal's rule accepts it.
        self.manifest["checks"][-1]["argv"] = ["sh", "-c", "true"]
        plan = self.plan()
        self.assertEqual(audit_execution_readiness(self.root, plan, True)["status"], "ready")
        self.assertEqual(self.seal_rule(plan), [])

    def test_a_kept_file_is_no_production_source_a_check_freezes(self):
        # The project's own runner script, which its test command names, is production source by its
        # suffix, and an exit check freezes what its command names: every such check was refused, also
        # where the script was kept (carry). A kept file is the original's in every candidate and no
        # author writes it, so a check that reads it is judged by nothing an author could have changed.
        self.script()
        self.manifest["carry"] = ["tools/run.sh"]
        plan = self.plan()
        result = audit_execution_readiness(self.root, plan, True)
        self.assertNotIn("check_freezes_production_source", self.codes(result))
        self.assertIn("script-syntax", result["coverage"]["usable_checks"])
        self.assertEqual(self.seal_rule(plan), [])  # and the seal's rule, asked as the seal asks it, agrees
        require_execution_readiness(self.root, plan, advisory=True)
        # A script that is not kept is refused as before, also beside one that is.
        (self.root / "tools/other.sh").write_text("#!/bin/sh\necho other\n")
        self.manifest["capabilities"][-1]["paths"].append("tools/other.sh")
        self.manifest["checks"].append({"name": "other-syntax", "argv": ["sh", "-n", "tools/other.sh"],
                                        "capabilities": ["tooling"], "compare": "exit", "role": "contract"})
        issues = [issue for issue in audit_execution_readiness(self.root, self.plan(), True)["issues"]
                  if issue["code"] == "check_freezes_production_source"]
        self.assertEqual([(issue["check"], issue["paths"]) for issue in issues], [("other-syntax", ["tools/other.sh"])])

    def node_project(self, argv, python=False, selected_python=False, **node):
        """A plan of a project whose one capability is not Python, with one exit check of ``argv``. Without
        ``python`` the fixture's Python source is taken away first: a project of another language. With
        ``selected_python`` a second selected capability owns one of the Python files (with ``python``
        alone they lie in the tree and no selected capability owns them: helper scripts)."""
        if not python:
            for name in ("core.py", "extra.py"):
                (self.root / name).unlink(missing_ok=True)
        (self.root / "web").mkdir(exist_ok=True)
        (self.root / "web/app.mjs").write_text("export const twice = (value) => value * 2;\n")
        (self.root / "tests/web.test.mjs").write_text("import test from 'node:test';\ntest('twice', () => {});\n")
        manifest = {"schema_version": 1, "name": "Web", "goal": "Keep the web code",
                    "capabilities": [{"id": "app", "label": "App", "required": True},
                                     {"id": "web", "label": "Web", "parent": "app", "required": True,
                                      "paths": ["web/app.mjs"], **node},
                                     *([{"id": "core", "label": "Core", "parent": "app", "required": True,
                                         "paths": ["core.py", "extra.py"]}] if selected_python else
                                       [{"id": "scripts", "label": "Scripts", "parent": "app",
                                         "paths": ["core.py", "extra.py"]}] if python else [])],
                    "checks": [{"name": "web-cases", "argv": argv, "capabilities": ["web"], "compare": "exit"},
                               *([{"name": "core-exit", "argv": [sys.executable, "-B", "tests/test_core.py"],
                                   "capabilities": ["core"], "compare": "exit"}] if selected_python else [])]}
        return plan_capabilities(self.root, manifest, excluded=["scripts"] if python and not selected_python else [])

    RUNNER = ["node", "--test", "--test-reporter=junit", "--test-reporter-destination={junit_path}", "tests/web.test.mjs"]
    AS_IT_WAS = ("Map at least one retained compare=output check to a selected source leaf; "
                 "exit codes alone are not behavior fingerprints.")

    def test_a_check_of_another_runner_that_reports_its_cases_is_a_behavior_contract(self):
        # A test runner of another ecosystem prints how long it took, so its output cannot be compared, and
        # an exit status alone was no behavior contract: such a project never had one. In a project without
        # Python source a check that says where its case report goes has its cases compared one by one.
        result = audit_execution_readiness(self.root, self.node_project(self.RUNNER), True)
        self.assertEqual((result["status"], result["coverage"]["output_contract_checks"],
                          result["coverage"]["case_report_checks"]), ("ready", ["web-cases"], ["web-cases"]))
        # Without a report it is an exit status, as before, and its owner is told the way.
        bare = audit_execution_readiness(self.root, self.node_project(["node", "--test", "tests/web.test.mjs"]), True)
        self.assertEqual(self.codes(bare), {"behavior_output_contract_missing"})
        said = next(issue["detail"] for issue in bare["issues"] if issue["code"] == "behavior_output_contract_missing")
        self.assertIn("names where its case report goes ({junit_path})", said)
        self.assertIn("go test -json", said)
        self.assertNotIn("case_report_checks", bare["coverage"])
        # Go's own runner writes no report file: with -json it prints its cases, and that counts the same.
        go = audit_execution_readiness(self.root, self.node_project(["go", "test", "-json", "-count=1", "./..."]), True)
        self.assertEqual(go["coverage"]["output_contract_checks"], ["web-cases"])
        self.assertIn("behavior_output_contract_missing",
                      self.codes(audit_execution_readiness(self.root, self.node_project(["go", "test", "./..."]), True)))

    def test_in_a_plan_with_python_source_a_case_report_makes_no_behavior_contract(self):
        # The rule is for a project of another language. In a plan that holds Python source the audit answers
        # as it always did: a command that only wraps pytest and names a report made a selection without an
        # output comparison ready, where it had been blocked.
        for argv in (["bash", "-c", "pytest --junitxml={junit_path}"], ["make", "test", "JUNIT={junit_path}"],
                     [sys.executable, "-B", "tests/test_core.py", "{junit_path}"]):
            self.manifest["checks"] = [self.check("core", argv=argv, compare="exit", test_nodes=[])]
            audit = self.audit()
            self.assertEqual(self.codes(audit), {"behavior_output_contract_missing"}, argv)
            self.assertEqual(audit["issues"][0]["detail"], self.AS_IT_WAS)  # word for word what it was
            self.assertEqual(audit["coverage"]["output_contract_checks"], [])
        # Also for a leaf of another language beside a selected Python capability: the selection decides, not
        # the leaf.
        mixed = audit_execution_readiness(self.root, self.node_project(self.RUNNER, python=True, selected_python=True), True)
        self.assertIn("behavior_output_contract_missing", self.codes(mixed))
        self.assertEqual(next(issue["detail"] for issue in mixed["issues"]
                              if issue["code"] == "behavior_output_contract_missing"), self.AS_IT_WAS)

    def test_python_files_that_no_selected_capability_owns_do_not_make_a_selection_pythons(self):
        # A TypeScript project with helper scripts in Python (a build script, a provider bridge): the tree
        # holds Python files, the selection owns none of them. Its vitest check's case report counts as it
        # does in a project without any Python file; asked of the whole inventory, such a project got nothing
        # of what a project of another language gets (found on a repository of a million lines of TypeScript).
        plan = self.node_project(self.RUNNER, python=True)
        self.assertTrue(any(name.endswith(".py") for name in plan["inventory"]))
        self.assertFalse(ecosystems.selection_has_python(plan))
        result = audit_execution_readiness(self.root, plan, True)
        self.assertEqual((result["status"], result["coverage"]["output_contract_checks"]), ("ready", ["web-cases"]))
        # The same tree with a selected capability that owns a Python file is a Python selection.
        self.assertTrue(ecosystems.selection_has_python(self.node_project(self.RUNNER, python=True, selected_python=True)))
        # A plan without a selection (a draft) is asked of all its source, as before.
        self.assertTrue(ecosystems.selection_has_python({"capabilities": [], "inventory": ["core.py", "web/app.mjs"]}))
        self.assertFalse(ecosystems.selection_has_python({"capabilities": [], "inventory": ["web/app.mjs"]}))

    def test_a_case_report_check_is_a_contract_only_when_its_run_on_the_original_reported_a_passed_case(self):
        # The audit counts such a check on the word of its command. Its run on the original settles it: a
        # report with a case that passed. A command that only names the placeholder, a report that never
        # appeared, and one without a passed case are an exit status and no behavior contract.
        from nanolize import execution
        job = self.root / "job"
        job.mkdir()

        def settled(result, coverage=None):
            (job / "execution-readiness.json").write_text(json.dumps({"status": "ready", "coverage": {
                "usable_checks": ["web-cases"], "output_contract_checks": ["web-cases"],
                "case_report_checks": ["web-cases"], **(coverage or {})}}))
            checks = [{"name": "web-cases", "status": "passed", **result}]
            if coverage:
                checks.append({"name": "cli-output", "status": "passed"})
            return execution._require_behavior_baseline({"job_dir": str(job)}, {"checks": checks})
        settled({"case_evidence": "available", "cases": {"passed": 2, "failed": 0, "errors": 0, "skipped": 0, "executed": 2}})
        for result in ({"case_evidence": "unavailable", "case_evidence_reason": "invalid_report"}, {},
                       {"case_evidence": "available", "cases": {"passed": 0, "failed": 0, "errors": 0, "skipped": 3, "executed": 0}}):
            with self.assertRaisesRegex(execution.BaselineUnusable, "left none with a passed case on the original") as refused:
                settled(result)
            self.assertEqual(refused.exception.kind, "no_behavior_contract")
            self.assertNotIn("was cut at", str(refused.exception))
        # A report that was lost with the end of the run's output: the refusal says so, and names the bound.
        with self.assertRaisesRegex(execution.BaselineUnusable, r"an exit status alone is no behavior fingerprint\. Of "
                                    r"web-cases: the report of its cases is its own output, and that was cut at 256 KiB, "
                                    r"the most that is kept of a check's output, so no case was read\. Split it into "
                                    r"checks that each run fewer tests"):
            settled({"case_evidence": "unavailable", "case_evidence_reason": "output_cut_at_256_kib"})
        # Beside an output comparison the job goes on: that one is its contract.
        settled({}, {"usable_checks": ["cli-output", "web-cases"], "output_contract_checks": ["cli-output", "web-cases"]})

    def test_a_selection_no_test_can_be_designed_for_is_told_so_before_submit(self):
        # Such a selection passes the Submit with the design on, and nothing is designed: a capability the
        # freeze then finds without a valid test goes to the policy for code that cannot be verified, which
        # by default keeps it as the original's. The review's receipt says so, in the audit's notes, where
        # before nothing did.
        for name in ("core.py", "extra.py"):
            (self.root / name).unlink()
        (self.root / "tool").mkdir()
        (self.root / "tool/main.go").write_text("package main\n\nfunc main() {}\n")
        manifest = {"schema_version": 1, "name": "Tool", "goal": "Keep the tool",
                    "capabilities": [{"id": "app", "label": "App", "required": True},
                                     {"id": "tool", "label": "Tool", "parent": "app", "required": True, "paths": ["tool/main.go"]}],
                    "checks": [{"name": "tool-cases", "argv": ["go", "test", "-json", "./..."], "capabilities": ["tool"]}]}
        plan = plan_capabilities(self.root, manifest)
        notes = check_notes(self.root, plan)
        # (And, since a job designs for Go where it has a build shell: what this selection lacks for that, a go.mod
        # at the project's top or the manifest's word for the module.)
        self.assertEqual([(note["code"], note["capabilities"]) for note in notes],
                         [("design_not_available", ["tool"]), ("build_shell_missing", ["tool"])])
        self.assertIn("build_shells.go", notes[1]["detail"])
        self.assertRegex(notes[0]["detail"], "No test is designed for this selection.*by default it is kept as the "
                                             "original's \\(untested=keep\\); untested=drop leaves it out of this "
                                             "edition.*untested=rewrite")
        self.assertEqual(audit_execution_readiness(self.root, plan, True)["notes"], notes)
        self.assertEqual(audit_execution_readiness(self.root, plan, True)["status"], "ready")  # a note blocks nothing
        # A selection of ES modules whose check starts another runner than the one a job designs files for
        # (here node's own) gets no designer either, and is told so. A selection a test can be designed for
        # has no such note: for it the refusals stand (test_vitest_design has both).
        notes = check_notes(self.root, self.node_project(self.RUNNER))
        self.assertEqual([(note["code"], note["capabilities"]) for note in notes], [("design_not_available", ["web"])])
        self.assertRegex(notes[0]["detail"], "as it stands: no retained check starts vitest")

    def test_a_selection_no_test_can_be_designed_for_is_not_refused_for_what_a_design_lacks(self):
        # A converted manifest with the design on and no pytest check was refused at Submit for the want of
        # a command that runs one designed test file (and of a runner for the designers). For a selection
        # that holds no source a job designs tests for, nothing would ever have been run with either.
        from nanolize import execution
        from nanolize.leaf_test_validity import validate_policy
        policy = validate_policy({})
        entry = {"surface": "external", "interface": ["The module exports twice, which doubles a number."]}
        plan = self.node_project(["node", "--test", "tests/web.test.mjs"], python=True, **entry)
        for runner in (["codex", "exec"], ["claude", "-p"]):
            self.assertEqual(execution.submission_refusals({"check_validation": policy, "runner_argv": runner}, plan), [])
        # A selection with Python source is refused as before, for each of the two.
        for node in self.manifest["capabilities"][1:]:
            node.update(surface="external", interface=["Public callable %s.run()" % node["id"]])
        self.manifest["checks"] = [self.check("core", test_nodes=[]), self.check("extra", test_nodes=[])]
        python = self.plan()
        said = execution.submission_refusals({"check_validation": policy, "runner_argv": ["codex", "exec"]}, python)
        self.assertRegex(said[0], "nothing says how to run one designed test file")
        said = execution.submission_refusals({"check_validation": policy, "runner_argv": ["claude", "-p"]}, python)
        self.assertRegex(said[0], "the test designers have no runner")

    def test_a_file_among_the_inputs_or_in_an_input_directory_is_frozen_like_one_the_command_names(self):
        self.script(argv=["sh", "-c", "true"], inputs=["tools"])
        plan = self.plan()
        issue = next(issue for issue in audit_execution_readiness(self.root, plan, True)["issues"]
                     if issue["code"] == "check_freezes_production_source")
        self.assertEqual((issue["check"], issue["paths"]), ("script-syntax", ["tools/run.sh"]))
        with self.assertRaisesRegex(ValueError, "freeze production implementation"):
            self.seal_rule(plan)

    def test_the_owner_is_told_the_simplest_remedy_for_the_way_the_file_is_frozen(self):
        # A command that runs a module freezes the module's files when the check compares exit codes; the
        # text said "every file its command names" and offered only to take the file out or drop the check.
        # Comparing the output freezes none of them, and both the audit and the seal accept that check.
        (self.root / "app").mkdir()
        (self.root / "app/__init__.py").write_text("")
        (self.root / "app/__main__.py").write_text("print('ran')\n")
        self.manifest["capabilities"][1]["paths"].append("app")
        self.manifest["checks"].append({"name": "runs", "argv": [sys.executable, "-m", "app"], "capabilities": ["core"],
                                        "compare": "exit", "role": "contract"})
        issue = next(issue for issue in audit_execution_readiness(self.root, self.plan(), True)["issues"]
                     if issue["code"] == "check_freezes_production_source")
        self.assertEqual(issue["paths"], ["app/__init__.py", "app/__main__.py"])
        self.assertRegex(issue["detail"], r"after -m the module's own files.*Compare the check's output instead "
                                          r"\(compare: output\), which freezes none of them \(app/__init__\.py, "
                                          r"app/__main__\.py\); or leave the file out of the command, or drop the check")
        self.assertNotIn("among its inputs", issue["detail"])
        self.manifest["checks"][-1]["compare"] = "output"
        plan = self.plan()
        self.assertEqual(audit_execution_readiness(self.root, plan, True)["status"], "ready")
        self.assertEqual(self.seal_rule(plan), [])
        # A file among the inputs is frozen whatever the check compares: the output is no remedy for it.
        self.manifest["checks"][-1]["inputs"] = ["./app/__main__.py"]
        issue = next(issue for issue in audit_execution_readiness(self.root, self.plan(), True)["issues"]
                     if issue["code"] == "check_freezes_production_source")
        self.assertRegex(issue["detail"], r"freezes the files and directories among its inputs \(\./app/__main__\.py\)")
        self.assertNotIn("compare: output", issue["detail"])

    def test_the_text_of_an_issue_names_a_bounded_number_of_paths(self):
        # The text goes to the owner's channel and into the error of a review that does not start: a check
        # with a directory of source among its inputs put every file's path into it.
        (self.root / "lib").mkdir()
        names = ["lib/module_%03d.py" % index for index in range(rewrite.MAX_REPORTED_PATHS + 25)]
        for name in names:
            (self.root / name).write_text("VALUE = 1\n")
        self.manifest["capabilities"][1]["paths"].append("lib")
        self.manifest["checks"][0]["inputs"] = ["lib"]
        issue = next(issue for issue in audit_execution_readiness(self.root, self.plan(), True)["issues"]
                     if issue["code"] == "check_freezes_production_source")
        self.assertEqual(issue["paths"], names)  # the record holds them all
        self.assertIn(names[rewrite.MAX_REPORTED_PATHS - 1] + ", ... 25 more.", issue["detail"])
        self.assertNotIn(names[rewrite.MAX_REPORTED_PATHS], issue["detail"])

    def test_the_text_names_the_inputs_that_bring_the_frozen_files_before_any_of_the_files(self):
        # The bounded text named the first fifty files and not the inputs that bring them: the owner who
        # narrowed the first input was refused again for the second, whose file the bound had cut.
        for directory, count in (("lib", rewrite.MAX_REPORTED_PATHS + 25), ("zlib", 1)):
            (self.root / directory).mkdir()
            for index in range(count):
                (self.root / directory / ("module_%03d.py" % index)).write_text("VALUE = 1\n")
            self.manifest["capabilities"][1]["paths"].append(directory)
        (self.root / "tools").mkdir()
        (self.root / "tools/run.sh").write_text("#!/bin/sh\necho hi\n")
        self.manifest["capabilities"][1]["paths"].append("tools/run.sh")
        self.manifest["checks"][0].update(inputs=["./lib", "zlib"])
        self.manifest["checks"].append({"name": "syntax", "argv": ["sh", "-n", "tools/run.sh"], "capabilities": ["core"],
                                        "compare": "exit", "role": "contract", "inputs": ["zlib/module_000.py"]})
        issues = {issue["check"]: issue for issue in audit_execution_readiness(self.root, self.plan(), True)["issues"]
                  if issue["code"] == "check_freezes_production_source"}
        text = issues["core"]["detail"]
        self.assertTrue(text.startswith("Check core would freeze production source as its own input (./lib, zlib), "), text)
        self.assertIn("among its inputs (./lib, zlib): name the files the check needs there", text)
        self.assertIn("The production source below them: lib/module_000.py, ", text)
        self.assertIn(", ... 26 more. A file that is a test", text)
        self.assertNotIn("zlib/module_000.py", text)  # cut by the bound, as before; its input is named
        self.assertEqual(len(issues["core"]["paths"]), rewrite.MAX_REPORTED_PATHS + 26)
        # A file that only the command names is named itself, beside the input: each with its own remedy.
        text = issues["syntax"]["detail"]
        self.assertTrue(text.startswith("Check syntax would freeze production source as its own input (tools/run.sh, "
                                        "zlib/module_000.py), "), text)
        self.assertIn("which freezes none of them (tools/run.sh); or leave the file out", text)
        self.assertIn("among its inputs (zlib/module_000.py): name the files", text)
        self.assertNotIn("below them", text)

    def test_a_retired_check_that_freezes_production_source_is_flagged_too(self):
        # The baseline freezes what every check of the manifest reads, also of the checks a selection
        # retires, and the seal's rule reads that record: the selection does not decide it.
        self.script(capability="extra")
        plan = self.plan()
        self.assertIn("script-syntax", {check["name"] for check in plan["checks"]["retired"]})
        result = audit_execution_readiness(self.root, plan, True)
        self.assertEqual([(issue["code"], issue["check"]) for issue in result["issues"]
                          if issue["code"] != "selected_leaf_checks_missing"],
                         [("check_freezes_production_source", "script-syntax")])
        with self.assertRaisesRegex(ValueError, "freeze production implementation"):
            self.seal_rule(plan)

    def test_a_test_module_that_a_check_runs_by_name_is_no_production_source_it_freezes(self):
        # The seal's one exception (rewrite.protected_files): a file that is source by its name, holds
        # test cases, is named by a check's pytest command and imported by no production file.
        (self.root / "selfcheck.py").write_text("def test_runs():\n    assert True\n")
        self.manifest["capabilities"][1]["paths"].append("selfcheck.py")
        self.manifest["checks"].append({"name": "selfcheck", "argv": [sys.executable, "-m", "pytest", "selfcheck.py"],
                                        "capabilities": ["core"], "compare": "exit", "role": "contract"})
        plan = self.plan()
        self.assertIn("selfcheck.py", plan["inventory"])
        result = audit_execution_readiness(self.root, plan, True)
        self.assertEqual((result["status"], result["coverage"]["usable_checks"]), ("ready", ["core", "selfcheck"]))
        self.assertEqual(self.seal_rule(plan), ["selfcheck.py"])

    def commit(self):
        """Commit the tree: what a job's worktrees will hold."""
        for argv in (["init", "-q"], ["add", "-A"],
                     ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Tree"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def linked_docs(self, commit=True):
        """A directory of documents with a link that leads out of it, as a check's input. The link is
        part of the commit, or (without ``commit``) a local one that Git ignores."""
        (self.root / "docs").mkdir()
        (self.root / "docs/index.rst").write_text("docs\n")
        (self.root / "CHANGELOG.rst").write_text("changes\n")
        if not commit:
            (self.root / ".gitignore").write_text("docs/changelog.rst\n")
            self.commit()
        (self.root / "docs/changelog.rst").symlink_to("../CHANGELOG.rst")
        if commit:
            self.commit()

    def test_a_retired_check_whose_inputs_the_commit_makes_unreadable_is_flagged_too(self):
        # The capture of the baseline fingerprints what every check of the manifest reads, also of a
        # check the selection retires, and stops at the first it cannot read: no selection starts.
        self.linked_docs()
        self.manifest["checks"][1]["inputs"] = ["docs"]
        plan = self.plan()
        self.assertEqual([check["name"] for check in plan["checks"]["retired"]], ["extra"])
        result = audit_execution_readiness(self.root, plan, True)
        self.assertEqual([(issue["code"], issue["check"], issue["paths"]) for issue in result["issues"]],
                         [("check_inputs_unavailable_in_commit", "extra", ["docs/changelog.rst"])])
        self.assertRegex(result["issues"][0]["detail"], r"leads out of it: docs/changelog\.rst\. The commit that a job "
                                                        r"rewrites holds the link \(docs/changelog\.rst\)")
        self.assertEqual(result["coverage"]["usable_checks"], ["core"])  # the retained check is as usable as it was
        # The audit a capture makes of its own plan leaves it to the capture, which names the input.
        self.assertEqual(audit_execution_readiness(self.root, plan, True, job=False)["status"], "ready")
        with self.assertRaisesRegex(ValueError, "symlink that leads out of it: docs/changelog.rst"):
            verification._verification_inputs(self.root, capability_verification._all_checks(plan))

    def test_an_advisory_audit_refuses_only_what_makes_a_job_fail_for_certain(self):
        # A controller job reports incomplete coverage as a gap of its delivery, so its audit is advisory.
        # What stops the capture of its baseline or the seal of its contract is no gap: it refuses.
        self.manifest["checks"] = []
        gaps = require_execution_readiness(self.root, self.plan(), advisory=True)
        self.assertEqual((gaps["status"], self.codes(gaps)),
                         ("blocked", {"selected_leaf_checks_missing", "behavior_output_contract_missing"}))
        self.linked_docs()
        self.manifest["checks"] = [self.check("core", inputs=["docs"])]
        with self.assertRaises(ReadinessBlocked) as refusal:
            require_execution_readiness(self.root, self.plan(), advisory=True)
        # Only the certain failure is the reason; the coverage it costs is the gap it would have been.
        self.assertEqual(set(refusal.exception.issues), {"check_inputs_unavailable_in_commit"})
        self.assertEqual(len(refusal.exception.details), 1)
        self.assertIn("docs/changelog.rst", refusal.exception.details[0])
        self.assertNotIn("docs/changelog.rst", str(refusal.exception))  # its own text names no path
        self.manifest["checks"] = [self.check("core")]
        self.script()
        with self.assertRaises(ReadinessBlocked) as refusal:
            require_execution_readiness(self.root, self.plan(), advisory=True)
        self.assertEqual(set(refusal.exception.issues), {"check_freezes_production_source"})
        self.assertIn("tools/run.sh", refusal.exception.details[0])
        self.assertEqual(CERTAIN_FAILURES, {"check_inputs_unavailable_in_commit", "check_freezes_production_source"})

    def test_an_input_that_only_the_checkout_lacks_is_no_certain_failure(self):
        # The audit of a submission reads the owner's checkout before any preparation has run; the job
        # captures in a worktree of the commit, after its recipes. An input that a recipe builds is
        # missing only here, and an ignored local link is not in the worktree at all: a controller job
        # goes on and observes the issue, as it always did, and a fixed job is refused, as it always was.
        (self.root / ".gitignore").write_text("tests/generated.json\n")
        self.commit()
        self.manifest["checks"][0]["inputs"] = ["tests/generated.json"]  # built by the owner's preparation
        plan = self.plan()
        observed = require_execution_readiness(self.root, plan, advisory=True)
        self.assertEqual([(issue["code"], issue["check"]) for issue in observed["issues"]
                          if issue["code"].startswith("check_")], [("check_inputs_unavailable", "core")])
        with self.assertRaisesRegex(ReadinessBlocked, "check_inputs_unavailable"):
            require_execution_readiness(self.root, plan)
        # Of a retired check nothing is said, as before: the capture will read what the worktree holds.
        self.manifest["checks"][0]["inputs"] = []
        self.manifest["checks"][1]["inputs"] = ["tests/generated.json"]
        plan = self.plan()
        self.assertEqual(audit_execution_readiness(self.root, plan, True)["status"], "ready")
        self.assertEqual(require_execution_readiness(self.root, plan)["status"], "ready")

    def test_a_local_link_that_git_ignores_is_no_certain_failure(self):
        self.linked_docs(commit=False)
        self.manifest["checks"][0]["inputs"] = ["docs"]
        plan = self.plan()
        observed = require_execution_readiness(self.root, plan, advisory=True)
        self.assertEqual([(issue["code"], issue["check"]) for issue in observed["issues"]
                          if issue["code"].startswith("check_")], [("check_inputs_unavailable", "core")])
        with self.assertRaisesRegex(ReadinessBlocked, "check_inputs_unavailable"):
            require_execution_readiness(self.root, plan)
        self.manifest["checks"][0]["inputs"] = []
        self.manifest["checks"][1]["inputs"] = ["docs"]  # the retired check
        plan = self.plan()
        for advisory in (False, True):
            self.assertEqual(require_execution_readiness(self.root, plan, advisory=advisory)["status"], "ready")

    def test_a_committed_link_on_the_way_to_an_input_is_a_certain_failure(self):
        # The other link that decides it by itself: the input, or a directory above it, is a link.
        (self.root / "data").mkdir()
        (self.root / "data/sample.json").write_text("{}\n")
        (self.root / "tests/data").symlink_to("../data")
        self.commit()
        self.manifest["checks"][1]["inputs"] = ["tests/data/sample.json"]
        result = audit_execution_readiness(self.root, self.plan(), True)
        self.assertEqual([(issue["code"], issue["check"], issue["paths"]) for issue in result["issues"]],
                         [("check_inputs_unavailable_in_commit", "extra", ["tests/data"])])
        # A link whose text stays inside the input and that leads nowhere yet decides nothing by itself:
        # what it points at may be built.
        (self.root / "tests/data").unlink()
        (self.root / "tests/data").mkdir()
        (self.root / "tests/data/current").symlink_to("built")
        self.commit()
        self.manifest["checks"][1]["inputs"] = ["tests/data"]
        self.assertEqual(audit_execution_readiness(self.root, self.plan(), True)["status"], "ready")

    def test_a_link_that_decides_nothing_does_not_hide_a_committed_one_that_does(self):
        # The walk of an input directory stopped at the first link it could not take. Where that one led
        # nowhere yet (a preparation builds what it points at), a committed link further on that leaves
        # the directory was never seen: the job was accepted and its capture failed after the preparation.
        self.linked_docs(commit=False)
        (self.root / ".gitignore").unlink()
        (self.root / "docs/built.json").symlink_to("generated/out.json")
        (self.root / "docs/release.rst").symlink_to("../CHANGELOG.rst")
        self.commit()
        self.manifest["checks"][1]["inputs"] = ["docs"]
        result = audit_execution_readiness(self.root, self.plan(), True)
        self.assertEqual([(issue["code"], issue["check"], issue["paths"]) for issue in result["issues"]],
                         [("check_inputs_unavailable_in_commit", "extra", ["docs/changelog.rst", "docs/release.rst"])])
        self.assertIn("a symlink that leads out of it: docs/changelog.rst. The commit", result["issues"][0]["detail"])
        # The same of the inputs of one check: one that is missing here, and one that a committed link leads to.
        (self.root / "data").mkdir()
        (self.root / "data/sample.json").write_text("{}\n")
        (self.root / "tests/data").symlink_to("../data")
        self.commit()
        self.manifest["checks"][1]["inputs"] = ["build/out.json", "tests/data/sample.json"]
        result = audit_execution_readiness(self.root, self.plan(), True)
        self.assertEqual([(issue["code"], issue["check"], issue["paths"]) for issue in result["issues"]],
                         [("check_inputs_unavailable_in_commit", "extra", ["tests/data"])])
        # Without a link that decides it, the first that cannot be read is named, as before.
        self.manifest["checks"][0]["inputs"] = ["build/out.json", "build/more.json"]  # read in name order
        self.manifest["checks"][1]["inputs"] = []
        issue = next(issue for issue in audit_execution_readiness(self.root, self.plan(), True)["issues"]
                     if issue["code"] == "check_inputs_unavailable")
        self.assertEqual(issue["detail"], "Verification input must be an existing file or directory: build/more.json")

    def input_issues(self, check, *inputs):
        """(the plan, its audit, the audit's issues about inputs) with ``inputs`` as the inputs of the
        retained check (0) or of the retired one (1), and none for the other."""
        for index in (0, 1):
            self.manifest["checks"][index]["inputs"] = list(inputs) if index == check else []
        plan = self.plan()
        result = audit_execution_readiness(self.root, plan, True)
        return plan, result, [(issue["code"], issue["check"], issue.get("paths")) for issue in result["issues"]
                              if "inputs" in issue["code"]]

    def test_a_link_that_leads_back_to_itself_is_an_input_that_cannot_be_read(self):
        # Following such a link never ends. Path.resolve raises RuntimeError for it before Python 3.13 and
        # returns a path after it, and the fingerprint asked it: before 3.13 the error came out of the audit
        # of a Submit, also for a link that Git ignores in an input of a retired check, which no worktree of
        # the job holds; after 3.13 a committed link to itself was not seen as what it is. Now the system is
        # asked, the link is never resolved, and the interpreter decides nothing.
        data = self.root / "tests/data"
        data.mkdir()
        (data / "case.json").write_text("{}\n")
        (self.root / ".gitignore").write_text("tests/data/loop\n")
        self.commit()
        (data / "loop").symlink_to("loop")
        # A local link that Git ignores: nothing is said of a retired check, and no strategy is refused.
        plan, result, issues = self.input_issues(1, "tests/data")
        self.assertEqual((result["status"], issues), ("ready", []))
        for advisory in (False, True):
            self.assertEqual(require_execution_readiness(self.root, plan, advisory=advisory)["status"], "ready")
        # Of a retained check: an input that cannot be read as the tree stands, which a controller job observes.
        plan, result, issues = self.input_issues(0, "tests/data")
        self.assertEqual(issues, [("check_inputs_unavailable", "core", None)])
        self.assertEqual(require_execution_readiness(self.root, plan, advisory=True)["status"], "blocked")
        with self.assertRaises(ReadinessBlocked) as refusal:  # the fixed strategy, for the gap in its coverage
            require_execution_readiness(self.root, plan)
        self.assertIn("check_inputs_unavailable", refusal.exception.issues)
        self.assertNotIn("check_inputs_unavailable_in_commit", refusal.exception.issues)
        # The commit holds the link: as written it leads to itself, so no worktree of the job can be read.
        (self.root / ".gitignore").write_text("")
        self.commit()
        for check, name in ((1, "extra"), (0, "core")):
            plan, result, issues = self.input_issues(check, "tests/data")
            self.assertEqual(issues, [("check_inputs_unavailable_in_commit", name, ["tests/data/loop"])])
            for advisory in (False, True):
                with self.assertRaisesRegex(ReadinessBlocked, "check_inputs_unavailable_in_commit"):
                    require_execution_readiness(self.root, plan, advisory=advisory)
        # In the words of the capture, which says it of the retained check's inputs in a job's worktree.
        detail = next(issue["detail"] for issue in result["issues"] if issue["code"] == "check_inputs_unavailable_in_commit")
        self.assertTrue(detail.startswith(
            "Cannot completely fingerprint verification inputs for check core: tests/data: Input directory contains a "
            "symlink that leads back to itself: tests/data/loop. The commit that a job rewrites holds the link "
            "(tests/data/loop)"), detail)
        with self.assertRaises(verification.LinkedInputs) as unread:
            verification._verification_inputs(self.root, capability_verification._all_checks(plan))
        self.assertEqual(unread.exception.links, ["tests/data/loop"])
        # Two links that lead to each other: neither decides it by its own text (without the other it
        # leads nowhere, and a preparation may build that), so the problem is not certain.
        (data / "loop").unlink()
        (data / "back").symlink_to("there")
        (data / "there").symlink_to("back")
        self.commit()
        plan, result, issues = self.input_issues(1, "tests/data")
        self.assertEqual((result["status"], issues), ("ready", []))
        plan, result, issues = self.input_issues(0, "tests/data")
        self.assertEqual(issues, [("check_inputs_unavailable", "core", None)])
        self.assertIn("a symlink that leads back to itself: tests/data/back",
                      next(issue["detail"] for issue in result["issues"] if issue["code"] == "check_inputs_unavailable"))
        self.assertEqual(require_execution_readiness(self.root, plan, advisory=True)["status"], "blocked")

    def test_a_missing_input_does_not_hide_a_committed_link_in_another_input_of_the_check(self):
        # The reported link, in an input directory beside an input that a preparation builds. The inputs
        # of a check were listed first, and where one could not be, none was walked: the job was accepted
        # at a controller's submission, and its capture failed on the link after the preparation.
        self.linked_docs()
        for inputs in (["fixtures/built", "docs"], ["docs", "fixtures/built"]):
            for check, name in ((1, "extra"), (0, "core")):
                with self.subTest(inputs=inputs, check=name):
                    plan, result, issues = self.input_issues(check, *inputs)
                    self.assertEqual(issues, [("check_inputs_unavailable_in_commit", name, ["docs/changelog.rst"])])
                    with self.assertRaisesRegex(ReadinessBlocked, "check_inputs_unavailable_in_commit"):
                        require_execution_readiness(self.root, plan, advisory=True)
        detail = next(issue["detail"] for issue in result["issues"] if issue["code"] == "check_inputs_unavailable_in_commit")
        self.assertTrue(detail.startswith(
            "Cannot completely fingerprint verification inputs for check core: docs: Input directory contains a "
            "symlink that leads out of it: docs/changelog.rst. The commit that a job rewrites holds the link"), detail)
        # No file of a check without a fingerprint is hashed for it: its inputs are walked for their links.
        self.assertEqual({hashed for _, hashed in self.read(plan)}, {False})
        # The missing input by itself is what it was: nothing certain, and nothing is said of a retired check.
        plan, result, issues = self.input_issues(1, "fixtures/built", "tests")
        self.assertEqual((result["status"], issues), ("ready", []))
        plan, result, issues = self.input_issues(0, "fixtures/built", "tests")
        self.assertEqual(issues, [("check_inputs_unavailable", "core", None)])
        self.assertEqual(next(issue["detail"] for issue in result["issues"] if issue["code"] == "check_inputs_unavailable"),
                         "Verification input must be an existing file or directory: fixtures/built")
        self.assertEqual(require_execution_readiness(self.root, plan, advisory=True)["status"], "blocked")
        # Nor is a link certain that only the checkout holds beside it.
        (self.root / "local").mkdir()
        (self.root / "local/index.rst").write_text("local\n")
        (self.root / ".gitignore").write_text("local/changelog.rst\n")
        self.commit()
        (self.root / "local/changelog.rst").symlink_to("../CHANGELOG.rst")
        self.assertEqual(self.input_issues(1, "fixtures/built", "local")[2], [])
        plan, result, issues = self.input_issues(0, "fixtures/built", "local")
        self.assertEqual(issues, [("check_inputs_unavailable", "core", None)])
        self.assertEqual(require_execution_readiness(self.root, plan, advisory=True)["status"], "blocked")

    def test_a_link_to_a_directory_above_it_is_read_by_its_text_and_never_entered(self):
        data = self.root / "tests/data"
        (data / "sub").mkdir(parents=True)
        (data / "sub/case.json").write_text("{}\n")
        (data / "sub/up").symlink_to("..")  # the input directory itself: the link stays inside it
        self.commit()
        plan, result, issues = self.input_issues(0, "tests/data")
        self.assertEqual((result["status"], issues), ("ready", []))
        read = verification._verification_inputs(self.root, capability_verification._all_checks(plan))
        self.assertEqual((read["core"]["tests/data"]["kind"], read["core"]["tests/data"]["files"]), ("directory", 1))
        # One that leads above the input leaves it as written: certain where the commit holds it.
        (data / "top").symlink_to("../..")
        self.assertEqual(self.input_issues(1, "tests/data")[2], [])
        self.assertEqual(self.input_issues(0, "tests/data")[2], [("check_inputs_unavailable", "core", None)])
        self.commit()
        for check, name in ((1, "extra"), (0, "core")):
            self.assertEqual(self.input_issues(check, "tests/data")[2],
                             [("check_inputs_unavailable_in_commit", name, ["tests/data/top"])])

    def test_a_plan_of_which_the_notes_cannot_be_read_is_a_value_error(self):
        # check_notes said so of a plan without its checks or its selection. What a candidate holds is read
        # of the plan as well, where a command names a tool file: a plan without its inventory came out as
        # KeyError, one with a null inventory or a carry that is no list as TypeError, also out of what
        # the start of a review calls.
        import types
        from nanolize import execution_server
        (self.root / ".github/workflows").mkdir(parents=True)
        (self.root / ".github/workflows/ci.yml").write_text("on: push\n")
        self.manifest["checks"].append({"name": "workflows", "capabilities": ["core"], "compare": "output",
                                        "role": "contract", "argv": ["ls", ".github/workflows"]})
        plan = self.plan()
        self.assertEqual([note["check"] for note in check_notes(self.root, plan)], ["workflows"])
        unreadable = {
            "without its inventory": {key: value for key, value in plan.items() if key != "inventory"},
            "a null inventory": {**plan, "inventory": None},
            "an inventory that is a number": {**plan, "inventory": 5},
            "a carry that is no list": {**plan, "manifest": {**plan["manifest"], "carry": 5}},
            "a measurement that is a list": {**plan, "size_measurement": ["core.py"]},
            "without its selection": {key: value for key, value in plan.items() if key != "selection"},
            "no plan": None,
        }
        for label, broken in unreadable.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, "requires a complete capability plan"):
                    check_notes(self.root, broken)
                # Nothing comes out where a review starts: such a plan has no note to tell there.
                self.assertEqual(execution_server._check_notes(types.SimpleNamespace(root=self.root, plan=broken)), [])

    def test_a_command_that_names_a_link_that_loops_raises_nothing(self):
        # The seal's rule reads the files that a pytest command names, and resolved each: for a link that
        # leads to itself that raised before Python 3.13, out of the audit and where a note is read.
        (self.root / "tests/loop").symlink_to("loop")
        self.script()
        self.manifest["checks"].append({"name": "looped", "argv": [sys.executable, "-m", "pytest", "tests/loop"],
                                        "capabilities": ["core"], "compare": "exit", "role": "contract"})
        self.manifest["checks"].append({"name": "workflows", "capabilities": ["core"], "compare": "output",
                                        "role": "contract", "argv": ["ls", ".github/workflows"]})
        (self.root / ".github/workflows").mkdir(parents=True)
        (self.root / ".github/workflows/ci.yml").write_text("on: push\n")
        plan = self.plan()
        result = audit_execution_readiness(self.root, plan, True)
        self.assertEqual([(issue["code"], issue["check"]) for issue in result["issues"] if issue["code"].startswith("check_")],
                         [("check_freezes_production_source", "script-syntax")])
        self.assertEqual(check_notes(self.root, plan), result["notes"])
        # With the script out of the command the seal accepts the contract, and the note is read.
        self.manifest["checks"][2]["argv"] = ["sh", "-c", "true"]
        plan = self.plan()
        result = audit_execution_readiness(self.root, plan, True)
        self.assertEqual((result["status"], [note["check"] for note in result["notes"]]), ("ready", ["workflows"]))
        self.assertEqual(check_notes(self.root, plan), result["notes"])

    def test_git_that_gives_no_answer_leaves_an_input_problem_uncertain(self):
        # Asking the commit refines what the audit knows. With Git missing, or slower than its limit, the
        # audit raised FileNotFoundError or TimeoutExpired, out of a Submit and out of the start of a review.
        silences = (FileNotFoundError(2, "No such file or directory", "git"),
                    subprocess.TimeoutExpired(["git", "ls-tree"], 60))
        self.linked_docs()
        self.manifest["checks"][0]["inputs"] = ["docs"]
        plan = self.plan()
        self.assertIn("check_inputs_unavailable_in_commit", self.codes(audit_execution_readiness(self.root, plan, True)))
        for silence in silences:
            with self.subTest(type(silence).__name__), patch("nanolize.repository.run_git", side_effect=silence):
                # The input cannot be read here, which is all that is known: a gap, as before the audit asked.
                observed = require_execution_readiness(self.root, plan, advisory=True)
                self.assertEqual([(issue["code"], issue["check"]) for issue in observed["issues"]
                                  if "inputs" in issue["code"]], [("check_inputs_unavailable", "core")])
        # A note needs a snapshot of the tree, which asks Git too: without an answer there is none to tell.
        self.manifest["checks"][0]["inputs"] = []
        self.manifest["checks"].append({"name": "workflows", "capabilities": ["core"], "compare": "output",
                                        "role": "contract", "argv": ["ls", ".github/workflows"]})
        (self.root / ".github/workflows").mkdir(parents=True)
        (self.root / ".github/workflows/ci.yml").write_text("on: push\n")
        self.commit()
        plan = self.plan()
        self.assertEqual([note["check"] for note in check_notes(self.root, plan)], ["workflows"])
        self.assertEqual(check_notes(self.root, plan), audit_execution_readiness(self.root, plan, True)["notes"])
        for silence in silences:
            with self.subTest(type(silence).__name__), patch("nanolize.repository.run_git", side_effect=silence):
                self.assertEqual(check_notes(self.root, plan), [])
                self.assertEqual(audit_execution_readiness(self.root, plan, True)["notes"], [])

    def read(self, plan, **options):
        """The inputs an audit of ``plan`` reads, and how: [(path, whether the contents were hashed)], sorted."""
        real, calls = verification._input_fingerprint, []

        def spy(root, relative, links=None, contents=True):
            calls.append((relative, contents))
            return real(root, relative, links, **({} if contents else {"contents": False}))

        with patch.object(verification, "_input_fingerprint", side_effect=spy):
            audit_execution_readiness(self.root, plan, True, **options)
        return sorted(calls)

    def test_an_audit_hashes_only_the_inputs_of_the_checks_whose_coverage_it_counts(self):
        # The seal's rule and the commit's links are asked of every check of the manifest, and the audit
        # fingerprinted the inputs of them all for it: nine times the time it took before, where a
        # selection retains one check in ten. Neither question needs the content of a file.
        (self.root / "tests/data").mkdir()
        (self.root / "tests/data/case.json").write_text("{}\n")
        self.manifest["checks"] = [self.check("core", inputs=["tests/data"]), self.check("extra", inputs=["tests/data"]),
                                   {**self.check("extra", inputs=["tests/data"]), "name": "more"}]
        plan = self.plan()
        self.assertEqual([check["name"] for check in plan["checks"]["retired"]], ["extra", "more"])
        # The retained check as before; of the two retired ones each input is walked, once for both.
        self.assertEqual(self.read(plan), [("tests/data", False), ("tests/data", True), ("tests/test_core.py", True),
                                           ("tests/test_extra.py", False)])
        # The audit a capture makes of its own plan asks neither question: it reads what it always read.
        self.assertEqual(self.read(plan, job=False), [("tests/data", True), ("tests/test_core.py", True)])
        # A retained check that another issue makes unusable covers nothing whatever its inputs hold.
        self.manifest["checks"][0]["test_nodes"] = ["tests/test_core.py::missing"]
        plan = self.plan()
        self.assertEqual(self.read(plan, job=False), [])
        self.assertEqual({hashed for _, hashed in self.read(plan)}, {False})

    def test_the_seals_rule_walks_only_an_input_that_can_hold_production_source(self):
        # Asked of every check at every audit, it walked every input directory, whatever lay below it.
        (self.root / "tests/data").mkdir()
        (self.root / "tests/data/case.json").write_text("{}\n")
        (self.root / "lib").mkdir()
        (self.root / "lib/module.py").write_text("VALUE = 1\n")
        inventory = ["core.py", "extra.py", "lib/module.py"]
        real, walked = rewrite._frozen_files, []

        def spy(root, inputs):
            walked.extend(inputs)
            return real(root, inputs)

        def refused(*inputs):
            return rewrite.frozen_production(self.root, {"checks": [], "verification_inputs": {"check": list(inputs)},
                                                         "snapshot": {"files": {}}}, inventory)[0].get("check", [])

        with patch.object(rewrite, "_frozen_files", side_effect=spy):
            self.assertEqual(refused("tests/data", "tests/test_core.py", "lib"), ["lib/module.py"])
        self.assertEqual(walked, ["lib"])
        # However an input is spelled, the answer is the one that a walk of every input gives.
        for spelled, found in ((".", inventory), ("./lib", ["lib/module.py"]), ("lib/", ["lib/module.py"]),
                               (str(self.root / "lib"), ["lib/module.py"]), ("tests/../lib", []),
                               ("core.py", ["core.py"]), ("tests", []), ("li", [])):
            with self.subTest(spelled):
                self.assertEqual(refused(spelled), found)
                self.assertEqual(sorted(real(self.root, [spelled]) & set(inventory)), found)

    def container(self):
        """Files that other tools run or obey (rewrite.acted_on): no candidate holds an author's."""
        (self.root / ".devcontainer").mkdir()
        (self.root / ".devcontainer/on-create-command.sh").write_text("#!/bin/sh\necho hi\n")
        (self.root / ".devcontainer/devcontainer.json").write_text('{"name": "dev"}\n')
        (self.root / ".github/workflows").mkdir(parents=True)
        (self.root / ".github/workflows/ci.yml").write_text("on: push\n")
        return [".devcontainer/devcontainer.json", ".devcontainer/on-create-command.sh", ".github/workflows/ci.yml"]

    def test_a_file_that_other_tools_obey_is_no_production_source_to_map_or_measure(self):
        # Integration never copies an author's file to such a path, so planning may not ask for one: the
        # script was production source by its suffix, had to be mapped, and counted toward the size.
        tools = self.container()
        plan = self.plan()
        self.assertEqual(sorted(plan["inventory"]), ["core.py", "extra.py"])
        self.assertEqual(plan["protected_files"], [])  # nothing is left unmapped
        self.assertEqual(discover_capabilities(self.root)["tool_files"], tools)  # listed apart, for the owner
        # The script is no part of the measured size. A tool's configuration file counts as it always did.
        measured = plan["size_measurement"]
        self.assertEqual(measured["excluded_files"][".devcontainer/on-create-command.sh"]["category"], "tool_file")
        self.assertEqual({name: entry["category"] for name, entry in measured["inventory"].items()},
                         {"core.py": "source", "extra.py": "source", ".devcontainer/devcontainer.json": "configuration",
                          ".github/workflows/ci.yml": "configuration"})
        self.assertEqual(audit_execution_readiness(self.root, plan, True)["status"], "ready")
        # A capability cannot own one: its path names nothing an author writes.
        self.manifest["capabilities"].append({"id": "container", "label": "Container", "parent": "app",
                                              "paths": [".devcontainer/on-create-command.sh"]})
        with self.assertRaisesRegex(ValueError, r"other tools run or obey.*\.devcontainer/on-create-command\.sh"):
            self.plan()
        # Nor a directory whose only source lies where an agent reads its files: the reason is the same.
        (self.root / "hooks/.claude").mkdir(parents=True)
        (self.root / "hooks/.claude/hook.py").write_text("print('hook')\n")
        (self.root / "hooks/README.md").write_text("Hooks.\n")
        self.manifest["capabilities"][-1]["paths"] = ["hooks"]
        with self.assertRaisesRegex(ValueError, r"Capability path names files that other tools run or obey.*: hooks;"):
            self.plan()
        (self.root / "hooks/.claude/hook.py").unlink()
        with self.assertRaisesRegex(ValueError, "Capability path matches no production source: hooks"):
            self.plan()

    def test_a_baseline_of_a_repository_with_a_tool_file_loads_like_one_saved_before_the_rule(self):
        # A saved plan is recomputed from its frozen inputs and has to equal what was saved. The plan had
        # got a list of the tool files, which no plan saved earlier has: every baseline captured before
        # stopped loading where the repository has a CI workflow, which a plan measures as it always did.
        (self.root / ".github/workflows").mkdir(parents=True)
        (self.root / ".github/workflows/ci.yml").write_text("on: push\n")
        self.commit()
        plan = self.plan()
        self.assertNotIn("tool_files", plan)
        self.assertEqual(plan["size_measurement"]["inventory"][".github/workflows/ci.yml"]["category"], "configuration")
        self.assertEqual(discover_capabilities(self.root)["tool_files"], [".github/workflows/ci.yml"])
        baseline = capability_verification.capture_capability_baseline(self.root, plan, allow_execution=True,
                                                                       check_validation=None)
        wrapper, _, _ = capability_verification.load_frozen_baseline(Path(baseline["baseline_path"]))
        self.assertEqual(wrapper["plan"]["size_measurement"], plan["size_measurement"])
        self.assertNotIn("tool_files", wrapper["plan"])

    def test_a_check_that_names_a_tool_file_no_candidate_holds_is_told_and_not_refused(self):
        # A check whose command reads such a file passes on no candidate: the file is left out of every
        # one. The audit reads the command's words only, so it says what it found and refuses nothing.
        self.container()
        self.manifest["checks"].append({
            "name": "container-entrypoint", "capabilities": ["core"], "compare": "output", "role": "contract",
            "argv": [sys.executable, "-c", "import json; print(json.load(open('.devcontainer/devcontainer.json'))['name'])"]})
        self.manifest["checks"].append({"name": "workflows", "capabilities": ["core"], "compare": "output",
                                        "role": "contract", "argv": ["ls", ".github/workflows"]})
        plan = self.plan()
        result = audit_execution_readiness(self.root, plan, True)
        self.assertEqual([(note["code"], note["check"], note["paths"]) for note in result["notes"]],
                         [("check_names_tool_file", "container-entrypoint", [".devcontainer/devcontainer.json"]),
                          ("check_names_tool_file", "workflows", [".github/workflows/ci.yml"])])
        self.assertEqual([note["capabilities"] for note in result["notes"]], [["core"], ["core"]])
        for note in result["notes"]:  # what is known, and what to do where the check does read the file
            self.assertRegex(note["detail"], r"If the check reads one, it fails on every candidate.*inputs.*carry")
        # A note blocks nothing: the audit is ready, the checks count, and no strategy is refused.
        self.assertEqual((result["status"], result["issues"]), ("ready", []))
        self.assertEqual(result["coverage"]["usable_checks"], ["container-entrypoint", "core", "workflows"])
        self.assertNotIn("check_names_tool_file", CERTAIN_FAILURES)
        for advisory in (False, True):
            self.assertEqual(require_execution_readiness(self.root, plan, advisory=advisory)["notes"], result["notes"])
        # Outside a job nothing is integrated: the tree keeps its files, and the checks can read them.
        self.assertEqual(audit_execution_readiness(self.root, plan, True, job=False)["notes"], [])
        # A retired check runs on no candidate: what it names does not matter.
        for check in self.manifest["checks"][-2:]:
            check["capabilities"] = ["extra"]
        self.assertEqual(audit_execution_readiness(self.root, self.plan(), True)["notes"], [])
        # Nor does a test below such a directory: tests are frozen wherever they lie, so every candidate
        # holds it. And a command that walks the project names no tool file by naming a directory above one.
        (self.root / ".github/tests").mkdir()
        (self.root / ".github/tests/test_workflow.py").write_text("print('ok')\n")
        self.manifest["checks"][-2:] = [
            {"name": "workflow-test", "capabilities": ["core"], "compare": "output", "role": "contract",
             "argv": [sys.executable, "-B", ".github/tests/test_workflow.py"]},
            {"name": "walk", "capabilities": ["core"], "compare": "output", "role": "contract", "argv": ["ls", "-R", "."]}]
        result = audit_execution_readiness(self.root, self.plan(), True)
        self.assertEqual((result["status"], result["notes"], result["coverage"]["usable_checks"]),
                         ("ready", [], ["core", "walk", "workflow-test"]))

    def test_a_check_that_only_mentions_a_tool_path_starts_a_job_under_every_strategy(self):
        # Each of these passes on every candidate: the path is left out, pruned, or handed on as a value.
        # The audit cannot tell that from a read, so it may not call the check a certain failure.
        self.container()
        (self.root / "AGENTS.md").write_text("Instructions for agents.\n")
        commands = {
            "ignore": ([sys.executable, "-m", "pytest", "-q", "--ignore=.github", "tests/test_core.py"], "exit"),
            "norecurse": ([sys.executable, "-m", "pytest", "-q", "-o", "norecursedirs=.git .github",
                           "tests/test_core.py"], "exit"),
            "compile": ([sys.executable, "-m", "compileall", "-q", "-x", ".github", "tests"], "exit"),
            "prune": (["find", ".", "-path", "./.github", "-prune", "-o", "-name", "core.py", "-print"], "output"),
            "data": ([sys.executable, "-c", "import sys; print('would write', sys.argv[1])", "AGENTS.md"], "output"),
        }
        for name, (argv, compare) in commands.items():
            self.manifest["checks"].append({"name": name, "argv": argv, "capabilities": ["core"], "compare": compare,
                                            "role": "contract"})
        plan = self.plan()
        result = audit_execution_readiness(self.root, plan, True)
        self.assertEqual((result["status"], result["issues"]), ("ready", []))
        self.assertEqual(result["coverage"]["usable_checks"], sorted(["core", *commands]))
        for advisory in (False, True):  # the fixed strategy, and the controller's
            self.assertEqual(require_execution_readiness(self.root, plan, advisory=advisory)["status"], "ready")
        # The owner is still told, in words that claim no more than a name.
        self.assertEqual({note["check"]: note["paths"] for note in result["notes"]},
                         {"ignore": [".github/workflows/ci.yml"], "norecurse": [".github/workflows/ci.yml"],
                          "compile": [".github/workflows/ci.yml"], "prune": [".github/workflows/ci.yml"],
                          "data": ["AGENTS.md"]})
        self.assertNotIn("would pass on none", " ".join(note["detail"] for note in result["notes"]))

    def test_a_test_below_a_tool_directory_that_the_seal_freezes_is_in_every_candidate(self):
        # What a candidate holds is the seal's to say. A file below a tool directory that is a test by its
        # name alone (no test runner imported, so planning took it for no test) is frozen by the seal like
        # any test; the audit had its own, narrower list and said that no candidate holds the file.
        (self.root / ".github/scripts").mkdir(parents=True)
        (self.root / ".github/scripts/test_release.py").write_text("print('released')\n")
        (self.root / ".github/scripts/build.py").write_text("print('built')\n")
        self.manifest["checks"].append({"name": "release", "capabilities": ["core"], "compare": "output",
                                        "role": "contract", "argv": [sys.executable, "-B", ".github/scripts/test_release.py"]})
        plan = self.plan()
        checks = capability_verification._all_checks(plan)
        protected = rewrite.protected_files(self.root, None, plan["inventory"], [], original={
            "snapshot": collect_snapshot(self.root), "checks": checks,
            "verification_inputs": verification._verification_inputs(self.root, checks)})
        self.assertIn(".github/scripts/test_release.py", protected)
        self.assertNotIn(".github/scripts/build.py", protected)
        result = audit_execution_readiness(self.root, plan, True)
        self.assertEqual((result["status"], result["notes"]), ("ready", []))
        self.assertEqual(discover_capabilities(self.root)["tool_files"], [".github/scripts/build.py"])
        # The script beside it is frozen by nothing: a check that names it is still pointed out.
        self.manifest["checks"][-1]["argv"][-1] = ".github/scripts/build.py"
        notes = audit_execution_readiness(self.root, self.plan(), True)["notes"]
        self.assertEqual([(note["check"], note["paths"]) for note in notes], [("release", [".github/scripts/build.py"])])

    def test_a_tool_file_that_is_a_frozen_input_or_carried_is_in_every_candidate(self):
        # The two ways the owner keeps such a file: a check freezes it (it is then the verifier's, and
        # the seal's rule has nothing to refuse, since the file is no production source), or the manifest
        # carries it.
        self.container()
        script = ".devcontainer/on-create-command.sh"
        self.manifest["checks"].append({"name": "container-shell-syntax", "capabilities": ["core"], "compare": "exit",
                                        "role": "contract", "argv": ["sh", "-n", script]})
        self.manifest["checks"].append({
            "name": "container-entrypoint", "capabilities": ["core"], "compare": "output", "role": "contract",
            "argv": [sys.executable, "-c", "import json; print(json.load(open('.devcontainer/devcontainer.json'))['name'])"],
            "inputs": [".devcontainer/devcontainer.json"]})
        plan = self.plan()
        result = audit_execution_readiness(self.root, plan, True)
        self.assertEqual((result["status"], result["coverage"]["usable_checks"]),
                         ("ready", ["container-entrypoint", "container-shell-syntax", "core"]))
        self.assertEqual(self.seal_rule(plan), [])  # the seal accepts what the audit accepts
        checks = capability_verification._all_checks(plan)
        protected = rewrite.protected_files(self.root, None, plan["inventory"], [], original={
            "snapshot": collect_snapshot(self.root), "checks": checks,
            "verification_inputs": verification._verification_inputs(self.root, checks)})
        self.assertLessEqual({script, ".devcontainer/devcontainer.json"}, set(protected))
        # Carried instead of declared as an input.
        del self.manifest["checks"][-1]["inputs"]
        self.assertEqual([note["code"] for note in audit_execution_readiness(self.root, self.plan(), True)["notes"]],
                         ["check_names_tool_file"])
        self.manifest["carry"] = [".devcontainer/devcontainer.json"]
        plan = self.plan()
        self.assertEqual(audit_execution_readiness(self.root, plan, True)["notes"], [])
        self.assertEqual(plan["size_measurement"]["excluded_files"][".devcontainer/devcontainer.json"]["category"], "carried")

    def test_uninspected_command_is_reported_without_claiming_static_import_coverage(self):
        self.manifest["checks"][0].pop("test_nodes")
        result = self.audit()
        self.assertEqual(result["coverage"]["uninspected_checks"], ["core"])

    def test_audit_is_deterministic_read_only_and_never_executes_target(self):
        (self.root / "setup.py").write_text(
            "from pathlib import Path\nPath('setup-ran').touch()\n"
        )
        self.manifest["capabilities"][1]["paths"].append("setup.py")
        (self.root / "tests/test_core.py").write_text(
            "from pathlib import Path\nPath('test-ran').touch()\nfrom core import run\nprint(run(3))\n"
        )
        plan = self.plan()
        original = copy.deepcopy(plan)
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with patch("subprocess.run", side_effect=AssertionError("no commands")), \
             patch("subprocess.Popen", side_effect=AssertionError("no processes")), \
             patch("runpy.run_path", side_effect=AssertionError("no target imports")):
            result = audit_execution_readiness(self.root, plan, True)
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result, audit_execution_readiness(self.root, plan, True))
        self.assertEqual(plan, original)
        after = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        json.dumps(result, allow_nan=False)

    def test_invalid_policy_and_plan_rejected(self):
        for flag in (False, "yes"):
            with self.assertRaisesRegex(ValueError, "requires behavior checks"):
                audit_execution_readiness(self.root, self.plan(), flag)
        with self.assertRaisesRegex(ValueError, "complete capability plan"):
            audit_execution_readiness(self.root, {})


class DraftExpectedTests(unittest.TestCase):
    """The draft job of a pair designs no tests: its audit is blocked for every selected leaf without a
    check of the original, and its baseline is then no oracle. That is every such draft job's state, and
    it has a code of its own, so that ``baseline_unusable`` stays the notice of a manifest that is wrong.

    Field report: of eight draft jobs three said baseline_unusable for this alone, and the rule an
    unattended host follows (cancel, correct the manifest, submit again) reads that event."""
    MISSING = {"code": "selected_leaf_checks_missing", "capabilities": ["render", "report"], "detail": "..."}
    OUTPUT = {"code": "behavior_output_contract_missing", "capabilities": ["render", "report"], "detail": "..."}
    OTHER = {"code": "check_inputs_unavailable", "check": "cli", "detail": "..."}

    @staticmethod
    def audit(*issues, usable=("cli",)):
        return {"status": "blocked" if issues else "ready", "issues": list(issues), "coverage": {"usable_checks": list(usable)}}

    def test_only_what_the_main_jobs_test_design_writes_is_expected_of_a_draft_job(self):
        from nanolize.execution_readiness import expected_of_draft
        ready = self.audit()
        self.assertTrue(expected_of_draft(self.audit(self.MISSING), ready))
        self.assertTrue(expected_of_draft(self.audit(self.MISSING, self.OUTPUT), ready))
        # Another issue beside them says something of the manifest, and so does a main job that has the same
        # issues (its design is off: the leaves stay without a check in both jobs).
        self.assertFalse(expected_of_draft(self.audit(self.MISSING, self.OTHER), ready))
        self.assertFalse(expected_of_draft(self.audit(self.MISSING), self.audit(self.MISSING)))
        self.assertFalse(expected_of_draft(ready, ready))
        for unknown in (None, {}, {"status": "unavailable", "issues": []}):
            self.assertFalse(expected_of_draft(self.audit(self.MISSING), unknown))

    def said(self, own, main, baseline, role="draft"):
        """The events of a capture whose baseline is no usable oracle, in a job of ``role`` with the audits
        ``own`` and ``main`` as the two jobs of a pair saved them: [(codes, message)]."""
        from types import SimpleNamespace
        from nanolize import execution, pair
        from nanolize.job_tools import freeze
        with tempfile.TemporaryDirectory() as directory:
            draft, other = Path(directory, "draft"), Path(directory, "main")
            for job, audit in ((draft, own), (other, main)):
                job.mkdir()
                if audit is not None:
                    (job / "execution-readiness.json").write_text(json.dumps(audit))
            config = {"job_dir": str(draft), **({pair.KEY: {"role": role, "partner_job_id": "m", "partner_job_dir": str(other),
                                                            "partner_root": directory}} if role else {})}
            events = []
            with patch.object(execution, "_event", side_effect=lambda job_dir, phase, message, **fields:
                              events.append((fields.get("event_codes"), message))):
                freeze._say_unusable(SimpleNamespace(config=config, job_dir=draft),
                                     freeze.usability(config, {"manifest": {"checks": []}}, baseline), baseline)
        return events

    def test_a_draft_job_whose_only_problem_is_that_it_designs_no_tests_says_so_with_a_code_of_its_own(self):
        passed = {"checks": [{"name": "cli", "status": "passed"}], "issues": [], "verification_status": "ready"}
        own, ready = self.audit(self.MISSING, self.OUTPUT), self.audit()
        (codes, message), = self.said(own, ready, passed)
        self.assertEqual(codes, ["draft_designs_no_tests"])  # before: ["baseline_unusable"]
        self.assertIn("This draft job designs no tests, so 2 selected leaves have no check of the original here", message)
        self.assertIn("expected of the draft job of a pair", message)
        self.assertNotIn("no usable oracle", message)
        # Everything else is the early notice it was: a main job or a single job in that state, ...
        for role in ("main", None):
            self.assertEqual([codes for codes, _ in self.said(own, ready, passed, role)], [["baseline_unusable"]])
        # ... a draft job whose audit holds another issue, or whose main job designs nothing either, ...
        self.assertEqual([codes for codes, _ in self.said(self.audit(self.MISSING, self.OTHER), ready, passed)],
                         [["baseline_unusable"]])
        self.assertEqual([codes for codes, _ in self.said(own, self.audit(self.MISSING), passed)], [["baseline_unusable"]])
        self.assertEqual([codes for codes, _ in self.said(own, None, passed)], [["baseline_unusable"]])
        # ... and one whose checks did not all pass on the original, or whose capture found an issue there:
        # the rule that names no_behavior_contract never looked at the checks, so this does.
        failed = {**passed, "checks": [{"name": "cli", "status": "failed"}]}
        flaky = {**passed, "issues": [{"code": "flaky_baseline_check", "check": "cli"}]}
        uncovered = {**passed, "leaf_coverage": {"status": "blocked", "missing": ["render"]}}
        for baseline in (failed, flaky, uncovered):
            (codes, message), = self.said(own, ready, baseline)
            self.assertEqual(codes, ["baseline_unusable"])
            self.assertIn("no usable oracle", message)


if __name__ == "__main__":
    unittest.main()
